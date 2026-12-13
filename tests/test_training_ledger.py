"""Independent dense full-step ledger. Compute expected rows before consuming any built IR."""
import json
from pathlib import Path
import pytest

from noblewoods.evaluate import plan_residency
from noblewoods.ir import Precision, Scenario
from noblewoods.mappers import CapacityError
from noblewoods.spec import HardwareSpec, MemoryLevel
from workloads.builders import BuildOptions, build_workload
from workloads.hf import load_config

MODEL = Path(__file__).resolve().parents[1] / 'examples/design/models/dense_training.json'


def expected_ledger(width, ffn, seq, tied, bias, causal, window=None):
    batch, layers, heads, kv_heads, vocab = 2, 2, 4, 2, 32
    tokens = batch * seq
    head = width // heads
    kvwidth = kv_heads * head
    visible = sum(min(row, window or seq) for row in range(1, seq+1)) if causal else seq*seq
    pairs = batch * heads * visible
    rows, score_cells = tokens * heads, tokens * heads * seq
    expected, params = {}, {'embed_tokens': vocab * width}

    def emit(name, kind, phase, read, write, ops=None, flops=None):
        assert name not in expected
        if flops is None:
            flops = sum(count * (2 if key == 'fma' else 1) for key, count in ops.items())
        expected[name] = (kind, phase, read, write, {k:v for k,v in (ops or {}).items() if v}, flops)

    def forward(name, read, write, **ops):
        emit(name, 'vector', 'train_fwd', read, write, ops)

    def backward(name, read, write, **ops):
        emit(name, 'vector', 'train_bwd', read, write, ops)

    def accumulation(name, size):
        backward(name, 4*size, 2*size, add=size)

    def parameter_product(name, parameter, m, n, k, ybytes=2):
        params[parameter] = n*k
        flop = 2*m*n*k
        emit(name, 'matmul', 'train_fwd', 2*(m*k+k*n), ybytes*m*n, flops=flop)
        if ybytes == 4:
            backward(f'{name}.bwd_dx.operand.0.cast', 4*m*n, 2*m*n, convert=m*n)
        emit(f'{name}.bwd_dx', 'matmul', 'train_bwd', 2*m*n+2*k*n, 2*m*k, flops=flop)
        emit(f'{name}.bwd_dw', 'matmul', 'train_bwd', 2*m*k+2*m*n, 4*k*n, flops=flop)

    def norm(name):
        e=tokens*width
        params[name] = width
        forward(name, 2*(e+width), 2*e+4*tokens, mul=3*e+tokens, reduce=e-tokens, add=tokens, rsqrt=tokens)
        backward(f'{name}.bwd', 4*e+2*width+4*tokens, 2*e+4*width, mul=5*e+4*tokens, fma=e,
                 reduce=2*e-tokens-width)

    def add_bias(name, size):
        params[name] = size
        e=tokens*size
        forward(name, 2*(size+e), 2*e, add=e)
        backward(f'{name}.bwd', 2*e, 4*size, reduce=(tokens-1)*size)

    def residual(name):
        e=tokens*width
        forward(name, 4*e, 2*e, add=e)
        backward(f'{name}.bwd', 2*e, 4*e)

    emit('embed', 'gather', 'train_fwd', tokens*(8+2*width), tokens*2*width, flops=0)
    emit('embed.bwd_scatter_add', 'gather', 'train_bwd', tokens*(8+6*width), tokens*4*width, {'add': tokens*width})
    if not tied:
        backward('embed.grad_zero', 0, 4*vocab*width)
    for i in range(layers):
        layer = f'L{i}'
        prev = 'residual' if i==0 else f'L{i-1}.mlp_residual_add'
        norm(f'{layer}.input_norm')
        accumulation(f'{layer}.input_norm.bwd.accumulate.grad.{prev}', tokens*width)
        for leaf, out in (('q',width),('k',kvwidth),('v',kvwidth)):
            key=f'{layer}.{leaf}_proj'
            parameter_product(key, f'{layer}.attn.{leaf}_proj', tokens, out, width)
            if bias:
                add_bias(f'{key}.bias',out)
        for leaf in ('q','k'):
            accumulation(f'{layer}.{leaf}_proj.bwd_dx.accumulate.grad.{layer}.block_in',tokens*width)
        rotary=tokens*(width+kvwidth)
        rope_read=2*rotary+2*seq*head
        forward(f'{layer}.rope',rope_read,2*rotary,mul=2*rotary,add=rotary)
        backward(f'{layer}.rope.bwd',rope_read,2*rotary,mul=2*rotary,add=rotary)
        q, kv = 2*tokens*width, 2*tokens*kvwidth
        scores, probs, dot = 4*score_cells, 2*score_cells, 2*pairs*head
        softmax={'compare':pairs-rows+(0 if causal else pairs), 'add':pairs, 'exp':pairs, 'reduce':pairs-rows,
                 'div':pairs, 'mul':pairs, 'convert':pairs}
        emit(f'{layer}.qk','matmul','train_fwd',q+kv,scores,flops=dot)
        forward(f'{layer}.softmax',scores,probs,**softmax)
        emit(f'{layer}.pv','matmul','train_fwd',probs+kv,q,flops=dot)
        backward(f'{layer}.qk.bwd_d0.operand.0.cast', scores, probs, convert=score_cells)
        emit(f'{layer}.qk.bwd_d0','matmul','train_bwd',probs+kv,q,flops=dot)
        emit(f'{layer}.qk.bwd_d1','matmul','train_bwd',probs+q,kv,flops=dot)
        emit(f'{layer}.pv.bwd_d0','matmul','train_bwd',q+kv,probs,flops=dot)
        emit(f'{layer}.pv.bwd_d1','matmul','train_bwd',q+probs,kv,flops=dot)
        backward(f'{layer}.softmax.bwd',2*probs,scores,mul=3*pairs,add=pairs,reduce=pairs-rows)
        if causal:
            emit(f'{layer}.qk.recompute','matmul','train_bwd',q+kv,scores,flops=dot)
            backward(f'{layer}.softmax.recompute',scores,probs,**softmax)
        parameter_product(f'{layer}.o_proj',f'{layer}.attn.o_proj',tokens,width,width)
        if bias:
            add_bias(f'{layer}.o_proj.bias',width)
        residual(f'{layer}.attn_residual_add')
        norm(f'{layer}.post_attn_norm')
        accumulation(f'{layer}.post_attn_norm.bwd.accumulate.grad.{layer}.attn_residual_add',tokens*width)
        parameter_product(f'{layer}.mlp.gate_up',f'{layer}.mlp.gate_up',tokens,2*ffn,width)
        if bias:
            add_bias(f'{layer}.mlp.gate_up.bias',2*ffn)
        e=tokens*ffn
        forward(f'{layer}.mlp.act',4*e,2*e,exp=e,add=e,div=e,mul=2*e)
        backward(f'{layer}.mlp.act.bwd',6*e,4*e,exp=e,add=2*e,div=e,fma=e,mul=5*e)
        parameter_product(f'{layer}.mlp.down',f'{layer}.mlp.down',tokens,width,ffn)
        if bias:
            add_bias(f'{layer}.mlp.down.bias',width)
        residual(f'{layer}.mlp_residual_add')
    norm('final_norm')
    parameter_product('lm_head','embed_tokens' if tied else 'lm_head',tokens,vocab,width,ybytes=4)
    cells = tokens*vocab
    forward('cross_entropy',4*cells+8*tokens,4*(tokens+1),compare=cells-tokens,add=cells+2*tokens,
            exp=cells+tokens,reduce=cells-1,mul=1)
    backward('cross_entropy.bwd',4*cells+12*tokens,4*cells,add=cells+tokens,exp=cells,mul=cells)
    for name,n in params.items():
        emit(f'opt.{name}.adamw','vector','optimizer',16*n,14*n,{'add':2*n,'mul':4*n,'fma':3*n,'rsqrt':n,
            'div':2*n,'convert':n})
    return expected


@pytest.mark.parametrize("width,ffn,seq,tied,bias,attention,window,resident", [
    (16, 24, 3, True, False, "dense_masked", None, 96076),
    (32, 12, 5, False, True, "skip_masked", None, 237764),
    (24, 32, 5, False, False, "skip_masked", 3, 212544),
])
def test_complete_training_ledger(tmp_path, width, ffn, seq, tied, bias, attention, window, resident):
    path = tmp_path / "config.json"
    expected = expected_ledger(width, ffn, seq, tied, bias, attention == "skip_masked", window)
    data = json.loads(MODEL.read_text())
    data.update(hidden_size=width, intermediate_size=ffn, vocab_size=32,
                tie_word_embeddings=tied, attention_bias=bias, mlp_bias=bias)
    if window:
        data.update(model_type="mistral", sliding_window=window)
    path.write_text(json.dumps(data))
    model = load_config(str(path))
    wl = build_workload(model, Scenario("train", 2, seq, Precision(weights="bf16", optimizer="fp32"),
                                        optimizer="adamw"), BuildOptions(attention_impl=attention))
    observed = {op.name: (op.kind, op.phase, op.read_bytes, op.write_bytes,
                          {key: count for key, count in op.vector_ops.items() if count}, op.flops) for op in wl.ops}
    assert len(observed) == len(wl.ops)
    assert observed == expected
    assert wl.resident_bytes() == resident

    # Bracket a single-tier fixture with known logical allocations and a separate staging extent.
    staged = 2 * seq * width
    def single_tier(capacity):
        return HardwareSpec("capacity fixture", [], [MemoryLevel("storage", capacity, 1, 0)])
    _, rows, used = plan_residency(single_tier(resident + staged), wl, reserved_bytes={"storage": staged})
    assert len(rows) == len(wl.tensors()) and used == {"storage": resident}
    with pytest.raises(CapacityError, match="fits in no memory level"):
        plan_residency(single_tier(resident + staged - 1), wl, reserved_bytes={"storage": staged})
