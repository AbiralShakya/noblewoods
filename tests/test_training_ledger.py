"""Independent dense full-step ledger. Compute expected rows before consuming any built IR."""
import json
from pathlib import Path
import pytest

from vlsr.evaluate import plan_residency
from vlsr.ir import Precision, Scenario
from vlsr.mappers import CapacityError
from vlsr.spec import HardwareSpec, MemoryLevel
from workloads.builders import BuildOptions, build_workload
from workloads.hf import load_config

try:
    from vlsr.engine_behaviour import ENGINE_BEHAVIOUR
except ImportError:       # an engine without the version module predates every numbered change
    ENGINE_BEHAVIOUR = 1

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
        if ENGINE_BEHAVIOUR < 5:   # since 5 its backward hands one gradient to both inputs: autograd runs no kernel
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
        # SiLU's 1/(1+exp(-x)): a 'recip' element op in the numbered engines (a divide on units without one).
        forward(f'{layer}.mlp.act',4*e,2*e,exp=e,add=e,mul=2*e,**{'div' if ENGINE_BEHAVIOUR < 5 else 'recip': e})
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
    if ENGINE_BEHAVIOUR >= 5:
        # The two adds of each of the two layers keep one gradient, not two (batch x tokens x width x 2 bytes each).
        resident -= 4 * (2 * seq * width * 2)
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


def test_fused_backward_attention_loads_each_input_once():
    """FlashAttention's backward computes the scores and the four products from one load of each tile."""
    from vlsr.evaluate import classify_transients, fused_groups
    from vlsr.spec import FusionSpec

    model = load_config(str(MODEL))
    workload = build_workload(model, Scenario("train_bwd", 1, 64, Precision(weights="bf16", optimizer="fp32"),
                                              optimizer="adamw"), BuildOptions(attention_impl="skip_masked"))
    def chip(*patterns):
        return HardwareSpec("fusion fixture", [], [MemoryLevel("storage", 1, 1, 0)], fusion=FusionSpec(patterns=patterns))

    hardware = chip("attention_bwd")
    held = classify_transients(workload, fused_groups(hardware, workload))
    loads, prefix = {}, "L0.attention.bwd"
    for i, op in enumerate(workload.ops):
        if op.fusion_group == prefix:
            for j, access in enumerate(op.accesses):
                if access.read_bytes and not access.tensor.transient and not held.get((i, j)):
                    loads[access.tensor.name] = loads.get(access.tensor.name, 0) + access.read_bytes / access.tensor.bytes
    assert loads == {"L0.attn_q": 1, "L0.attn_k": 1, "L0.attn_v": 1, "grad.L0.attn_out": 1}
    # separate kernels each load their own inputs
    hardware = chip("none")
    assert not any(classify_transients(workload, fused_groups(hardware, workload)).values())


@pytest.mark.parametrize("parallelism,layer_counts", [({"pp": 2}, [1, 1]), ({"tp": 2}, None), ({}, None)])
def test_backward_attention_keeps_its_scores_inside_the_kernel(parallelism, layer_counts):
    """Pipeline, tensor-parallel and one-GPU backward passes: nothing of size queries x keys leaves the fused kernel."""
    from vlsr.evaluate import classify_transients, fused_groups
    from vlsr.ir import Parallelism
    from vlsr.spec import FusionSpec

    stage = {} if layer_counts is None else {"pp_stage": 1, "layer_counts": layer_counts}
    workload = build_workload(load_config(str(MODEL)), Scenario(
        "train_bwd", 2, 64, Precision(weights="bf16", optimizer="fp32"), optimizer="adamw",
        parallelism=Parallelism(**parallelism)), BuildOptions(attention_impl="skip_masked"), **stage)
    hardware = HardwareSpec("fusion fixture", [], [MemoryLevel("storage", 1, 1, 0)],
                            fusion=FusionSpec(patterns=("attention_bwd",)))
    held = classify_transients(workload, fused_groups(hardware, workload))
    kernel = [(i, op) for i, op in enumerate(workload.ops) if op.fusion_group == "L1.attention.bwd"]
    assert kernel and all(op.fusion_kind == "attention_bwd" for _, op in kernel)
    names = [op.name for _, op in kernel]
    assert names.index("L1.qk.recompute") < names.index("L1.softmax.recompute") < names.index("L1.pv.bwd_d0")
    assert names.count("L1.qk.recompute") == 1
    transient = [held[i, j] for i, op in kernel for j, access in enumerate(op.accesses) if access.tensor.transient]
    assert transient and all(transient)
    # and no other operation touches a transient of the kernel
    inside = {access.tensor.name for _, op in kernel for access in op.accesses if access.tensor.transient}
    group = {op.name for _, op in kernel}
    assert not [op.name for op in workload.ops if op.layer == 1 and op.name not in group
                and inside & {access.tensor.name for access in op.accesses}]


def test_gated_deltanet_backward_has_both_gradients_of_each_chunk_product():
    """Counted by torch's FlopCounterMode on the Hugging Face Qwen3.5 model (2 layers, 256 tokens, chunks of 64).

    Forward matmul FLOPs agree exactly apart from the triangular solves, which torch does not count. Backward chunk
    products: 44,040,192 in autograd, plus 2,097,152 for the first chunk's zero state and the last state's unused update,
    which autograd skips."""
    raw = json.loads((Path(__file__).parent / "fixtures/hf_configs/qwen3_5_2b/config.json").read_text())
    raw["text_config"].update(
        hidden_size=256, intermediate_size=512, num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, linear_num_key_heads=4, linear_num_value_heads=4,
        linear_key_head_dim=32, linear_value_head_dim=32, vocab_size=1000, full_attention_interval=2)
    from workloads.hf import config_from_dict

    products = {}
    for phase in ("train_fwd", "train_bwd"):
        workload = build_workload(config_from_dict(raw), Scenario(
            phase, 1, 256, Precision(weights="bf16", optimizer="fp32"), optimizer="adamw"),
            BuildOptions(attention_impl="dense_masked", gdn_chunk_size=64, hybrid_training=True))
        products[phase] = {op.name: op.flops for op in workload.ops if op.kind == "matmul"}
    solve = 4_128_768
    assert sum(products["train_fwd"].values()) - solve == 839_656_448 - 795_648       # torch's total less its convolution
    backward = products["train_bwd"]
    chunk = sum(v for k, v in backward.items() if ".chunk_" in k and ".bwd_d" in k)
    assert chunk - solve == 44_040_192 + 2_097_152
    assert sum(v for k, v in backward.items() if ".chunk_" not in k) == 1_505_755_136 + 2 * 67_108_864
