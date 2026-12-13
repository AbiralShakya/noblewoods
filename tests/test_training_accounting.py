"""Independent dense training identities at the logical operand boundary."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from noblewoods.evaluate import _operation_dependencies
from noblewoods.ir import Parallelism, Precision, Scenario
from workloads.builders import BuildOptions, build_workload
from workloads.hf import load_config


MODEL = Path(__file__).resolve().parents[1] / "examples/design/models/dense_training.json"


def model(tmp_path, *, width=16, hidden=24, tie=False, bias=False, **changes):
    data = json.loads(MODEL.read_text())
    data.update(hidden_size=width, intermediate_size=hidden, vocab_size=32,
                attention_bias=bias, mlp_bias=bias, tie_word_embeddings=tie)
    data.update(changes)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))
    return load_config(str(path))


def step(cfg, *, batch=2, seq=5, dp=1, microbatches=1, optimizer="adamw", attention="dense_masked"):
    return build_workload(cfg, Scenario("train", batch, seq, Precision(weights="bf16", optimizer="fp32"),
                                        Parallelism(dp=dp, microbatches=microbatches), optimizer),
                          BuildOptions(attention_impl=attention, muon_ns_iterations=2))


def ops_of(workload):
    ops = {op.name: op for op in workload.ops}
    assert len(ops) == len(workload.ops)
    return ops


def gemm(op, shape, read, write):
    m, n, k, count = shape
    assert (op.m, op.n, op.k, op.count) == shape
    assert op.flops == 2 * m * n * k * count
    assert (op.read_bytes, op.write_bytes) == (read, write)


@pytest.mark.parametrize("width,ffn,seq,tied,bias", [(16, 24, 3, True, False), (32, 12, 5, False, True)])
def test_parameter_gemms_and_adamw_per_op(tmp_path, width, ffn, seq, tied, bias):
    batch, vocab, layers, qheads, kvheads = 2, 32, 2, 4, 2
    tokens, head = batch * seq, width // qheads
    wl = step(model(tmp_path, width=width, hidden=ffn, tie=tied, bias=bias), batch=batch, seq=seq)
    ops = ops_of(wl)
    projections = {"lm_head": (width, vocab, "embed_tokens" if tied else "lm_head")}
    params = {"embed_tokens": vocab * width, "final_norm": width}
    for layer in range(layers):
        root = f"L{layer}"
        params.update({f"{root}.input_norm": width, f"{root}.post_attn_norm": width})
        for key, input_width, output_width in (
            ("q_proj", width, width), ("k_proj", width, kvheads * head),
            ("v_proj", width, kvheads * head), ("o_proj", width, width),
            ("mlp.gate_up", width, 2 * ffn), ("mlp.down", ffn, width),
        ):
            weight = f"{root}.{'attn.' if 'proj' in key else ''}{key}"
            projections[f"{root}.{key}"] = (input_width, output_width, weight)
            if bias:
                name = f"{root}.{key}.bias"
                params[name] = output_width
                grad = ops[f"{name}.bwd"]
                assert grad.vector_ops == {"reduce": (tokens - 1) * output_width}
                assert (grad.read_bytes, grad.write_bytes) == (2 * tokens * output_width, 4 * output_width)
    assert set(projections) == {op.name for op in wl.ops if op.phase == "train_fwd" and op.kind == "matmul"
                                and any(a.tensor.cls in {"weight", "embedding_table"} for a in op.accesses)}
    for name, (k, n, weight) in projections.items():
        params[weight] = k * n
        gemm(ops[name], (tokens, n, k, 1), 2 * (tokens * k + k * n), 4 * tokens * n if name == "lm_head" else 2 * tokens * n)
        dy = 2 * tokens * n
        gemm(ops[f"{name}.bwd_dx"], (tokens, k, n, 1), dy + 2 * k * n, 2 * tokens * k)
        gemm(ops[f"{name}.bwd_dw"], (k, n, tokens, 1), dy + 2 * tokens * k, 4 * k * n)
    multiply_parameters = sum(k * n for k, n, _ in projections.values())
    assert sum(ops[key + suffix].flops for key in projections for suffix in ("", ".bwd_dx", ".bwd_dw")) == 6 * tokens * multiply_parameters
    assert {f"opt.{p}.adamw" for p in params} == {op.name for op in wl.ops if op.phase == "optimizer"}
    for name, n in params.items():
        op = ops[f"opt.{name}.adamw"]
        assert op.vector_ops == {"add": 2 * n, "mul": 4 * n, "fma": 3 * n, "rsqrt": n, "div": 2 * n, "convert": n}
        assert (op.read_bytes, op.write_bytes) == (16 * n, 14 * n)
        assert {a.tensor.cls for a in op.accesses} >= {"gradient", "master_weight", "optimizer_state"}
    scatter = ops["embed.bwd_scatter_add"]
    assert scatter.flops == tokens * width
    assert (scatter.read_bytes, scatter.write_bytes) == (tokens * (2 * width + 8 + 4 * width), tokens * 4 * width)
    assert ("embed.grad_zero" not in ops) == tied
    assert len([o for o in wl.ops if ".accumulate.grad.L0.block_in" in o.name]) == 2


@pytest.mark.parametrize("attention,keys", [("dense_masked", 25), ("skip_masked", 15)])
def test_attention_saved_or_before_use(tmp_path, attention, keys):
    batch, seq, heads, kv_heads, width = 2, 5, 4, 2, 16
    wl = step(model(tmp_path, width=width), batch=batch, seq=seq, attention=attention)
    ops = ops_of(wl)
    ids = {name: i for i, name in enumerate(ops)}
    deps = list(_operation_dependencies(wl, False))
    pairs, rows = batch * heads * keys, batch * heads * seq
    for layer in range(2):
        prefix = f"L{layer}"
        for what in ("qk", "pv"):
            op = ops[f"{prefix}.{what}"]
            assert op.count == batch * kv_heads
            assert op.flops == 2 * pairs * (width // heads)
            for operand in range(2):
                assert ops[f"{prefix}.{what}.bwd_d{operand}"].flops == op.flops
        softmax = ops[f"{prefix}.softmax.bwd"]
        assert softmax.vector_ops == {"mul": 3 * pairs, "add": pairs, "reduce": pairs - rows}
        assert softmax.read_bytes == 2 * 2 * rows * seq
        assert softmax.write_bytes == 4 * rows * seq
        pv_gradient = ids[f"{prefix}.pv.bwd_d1"]
        probability = ops[f"{prefix}.softmax"].accesses[-1].tensor
        if attention == "skip_masked":
            qk, normal = (ids[f"{prefix}.{op}.recompute"] for op in ("qk", "softmax"))
            assert qk < normal < pv_gradient and qk in deps[normal][0]
            assert normal in deps[pv_gradient][0]
            assert probability.transient
        else:
            assert not probability.transient
            assert not any(key.endswith(".recompute") for key in ops)
            assert ids[f"{prefix}.softmax"] in deps[pv_gradient][0]


def test_serial_accumulation_and_dp_lifetimes(tmp_path):
    cfg = model(tmp_path)
    split = step(cfg, batch=8, dp=2, microbatches=2)
    whole = step(cfg, batch=8, dp=2)
    single = step(cfg, batch=4)
    ops = ops_of(split)
    ids = {name: i for i, name in enumerate(ops)}
    assert ids["L0.q_proj.bwd_dw"] < ids["mb2.embed"] < ids["mb2.L0.q_proj.bwd_dw"] < ids["grad_sync.dense.direct.reduce_scatter.0"]
    weight_grad = lambda op: next(a for a in op.accesses if a.tensor.cls == "gradient")
    first, second = (weight_grad(ops[name]) for name in ("L0.q_proj.bwd_dw", "mb2.L0.q_proj.bwd_dw"))
    assert first.tensor == second.tensor
    assert first.read_bytes == 0
    assert second.read_bytes == first.write_bytes == second.write_bytes
    assert ops["L0.q_proj"].m * 2 == ops_of(whole)["L0.q_proj"].m
    assert split.resident_bytes({"activation"}) < whole.resident_bytes({"activation"})
    assert len([o for o in split.ops if o.phase == "optimizer"]) == len([o for o in whole.ops if o.phase == "optimizer"])
    assert not any(o.kind == "collective" for o in single.ops)
    pack = ops["grad_sync.dense.pack"]
    receive = ops["grad_sync.dense.direct.reduce_scatter.0"]
    add = ops[f"{receive.name}.add"]
    send = ops["grad_sync.dense.direct.all_gather.0"]
    unpack = ops["grad_sync.dense.unpack"]
    width, hidden, vocab, layers = 16, 24, 32, 2
    params = 2 * vocab * width + width + layers * (2 * width + 3 * width**2 + 3 * width * hidden)
    payload = params * 4
    assert pack.read_bytes == pack.write_bytes == unpack.read_bytes == unpack.write_bytes == payload
    assert receive.collective_bytes == send.collective_bytes == payload // 2
    assert (add.read_bytes, add.write_bytes, add.flops) == (payload, payload // 2, params // 2)
    assert receive.accesses[-1].tensor == add.accesses[0].tensor
    assert add.accesses[-1].tensor == send.accesses[0].tensor
    assert send.accesses[-1].tensor in {access.tensor for access in unpack.accesses if access.read_bytes}
    deps = list(_operation_dependencies(split, True))
    for predecessor, successor in (("mb2.L0.q_proj.bwd_dw", pack.name), (pack.name, receive.name),
                                   (receive.name, add.name), (add.name, send.name), (send.name, unpack.name),
                                   (unpack.name, "opt.L0.attn.q_proj.adamw")):
        assert ids[predecessor] in deps[ids[successor]][0]


def test_muon_rectangular_polynomial_exact_bytes(tmp_path):
    ops = ops_of(step(model(tmp_path, width=16, hidden=12), optimizer="muon"))
    prefix = "opt.L0.mlp.gate_up"
    # Two 12x16 matrices use a 12x12 Gram for each. BF16 X, A and B, FP32 momentum.
    m, n, matrices = 12, 16, 2
    xb, ab = 2 * m * n * matrices, 2 * m * m * matrices
    for iteration in range(2):
        suffix = f"12x16.0.{iteration}"
        gemm(ops[f"{prefix}.ns_xxt.{suffix}"], (m, m, n, matrices), xb, ab)
        gemm(ops[f"{prefix}.ns_a2.{suffix}"], (m, m, m, matrices), ab, ab)
        gemm(ops[f"{prefix}.ns_bx.{suffix}"], (m, n, m, matrices), ab + xb, xb)
        poly = ops[f"{prefix}.gram_polynomial.{suffix}"]
        assert (poly.read_bytes, poly.write_bytes, poly.flops) == (2 * ab, ab, 3 * m * m * matrices)
        assert len({a.tensor.name for a in poly.accesses}) == 2
    assert ops[f"{prefix}.normalize.12x16.0"].read_bytes == xb
    assert ops[f"{prefix}.muon_momentum"].read_bytes == 8 * m * n * matrices
    assert ops[f"{prefix}.muon_update"].write_bytes == 6 * m * n * matrices
    assert "opt.embed_tokens.adamw" in ops


def test_rms_silu_loss_chain_against_finite_differences():
    # The oracle differentiates the actual scalar objectives, independently of operation counts.
    x = np.array([-.4, .8, .2])
    gamma = np.array([.9, 1.3, .6])
    up = np.array([1.4, -.3, .7])
    eps = 1e-5
    r = 1 / np.sqrt(np.mean(x * x) + eps)
    y = x * r * gamma
    sigmoid = 1 / (1 + np.exp(-y))
    logits = up * y * sigmoid
    dlogits = np.exp(logits) / np.exp(logits).sum() - np.array([0, 1, 0])
    dy = dlogits * up * sigmoid * (1 + y * (1 - sigmoid))
    q = dy * gamma
    dx = r * q - x * (r**3 / x.size) * np.dot(q, x)

    def loss(values):
        g = values / np.sqrt(np.mean(values**2) + eps) * gamma
        scores = up * g / (1 + np.exp(-g))
        return np.log(np.exp(scores).sum()) - scores[1]

    finite = np.array([(loss(x + eps * d) - loss(x - eps * d)) / (2 * eps) for d in np.eye(x.size)])
    np.testing.assert_allclose(dx, finite, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("iterations", [0, -2, "2", True, 2.5, None])
def test_malformed_muon_iterations(tmp_path, iterations):
    scenario = Scenario("train", 1, 4, optimizer="muon")
    with pytest.raises(ValueError, match=r"BuildOptions.muon_ns_iterations.*positive integer"):
        build_workload(model(tmp_path), scenario, replace(BuildOptions(), muon_ns_iterations=iterations))


def test_matrix_input_casts_are_charged_and_shared(tmp_path):
    cfg = model(tmp_path)
    wl = step(cfg)
    ops = ops_of(wl)
    for producer, consumers, elements in (
        ("cross_entropy.bwd", ("lm_head.bwd_dx", "lm_head.bwd_dw"), 10 * 32),
        ("L0.softmax.bwd", ("L0.qk.bwd_d0", "L0.qk.bwd_d1"), 2 * 4 * 5 * 5),
    ):
        original = ops[producer].accesses[-1].tensor
        casts = [op for op in wl.ops if op.vector_ops == {"convert": elements} and
                 any(a.tensor == original and a.read_bytes for a in op.accesses) and
                 any(a.tensor == op.accesses[-1].tensor for a in ops[consumers[0]].accesses)]
        cast, = casts
        assert (cast.read_bytes, cast.write_bytes) == (4 * elements, 2 * elements)
        for consumer in consumers:
            gemm_op = ops[consumer]
            reads = [a.tensor for a in gemm_op.accesses if a.read_bytes]
            assert cast.accesses[-1].tensor in reads and original not in reads
            assert all(t.fmt == gemm_op.compute_fmt for t in reads)
    options = BuildOptions(attention_impl="dense_masked", score_fmt="bf16")
    mixed = build_workload(cfg, Scenario("train", 2, 5, Precision(compute="fp32"),
                                        optimizer="adamw"), options)
    ops = ops_of(mixed)
    assert "convert" not in ops["L0.softmax"].vector_ops
    assert not ops["L0.softmax"].accesses[-1].tensor.transient
    assert all(a.tensor.fmt == "fp32" for a in ops["L0.q_proj"].accesses if a.read_bytes)


def test_training_attention_override_materializes_only_floating_operands(tmp_path):
    cfg = model(tmp_path)
    scenario = Scenario("train", 2, 5, optimizer="adamw")
    for fmt in ("fp32", "fp8_e4m3"):
        options = BuildOptions(attention_impl="dense_masked", attention_compute_fmt=fmt)
        ops = ops_of(build_workload(cfg, scenario, options))
        qk = ops["L0.qk"]
        for index, access in enumerate(a for a in qk.accesses if a.read_bytes):
            cast = ops.get(f"L0.qk.operand.{index}.cast")
            if fmt == "fp32":
                assert cast is not None and cast.accesses[-1].tensor == access.tensor
                assert cast.read_bytes * 2 == cast.write_bytes == access.read_bytes
                assert access.tensor.fmt == fmt
            else:
                assert cast is None and access.tensor.fmt == "bf16"
        assert ("L0.attn_operand_convert" in ops) == (fmt == "fp8_e4m3")


def test_optimizer_recurrences_match_selected_ir(tmp_path):
    # Scalar AdamW reference uses uncoupled decay and the two independently normalized moments.
    # A numerical derivative of the first update verifies epsilon placement.
    ops = ops_of(step(model(tmp_path)))
    adam = ops["opt.final_norm.adamw"]
    count = 16
    assert adam.vector_ops == {"add": 2 * count, "mul": 4 * count, "fma": 3 * count,
                               "rsqrt": count, "div": 2 * count, "convert": count}
    def reference(p, grad):
        return p * (1 - .001 * .01) - .001 * grad / (abs(grad) + .01)

    # Evaluate the per-element recipe represented by the IR, including the reciprocal rsqrt.
    def lowered(p, grad):
        m = (1 - .9) * grad
        variance = (1 - .999) * (grad * grad)
        inv_root = 1 / np.sqrt(variance / (1 - .999))
        return p * (1 - .001 * .01) - (.001 / (1 - .9)) * m / (1 / inv_root + .01)

    for g in (-.3, .125):
        assert lowered(.5, g) == pytest.approx(reference(.5, g), abs=1e-15)

    steps = ops_of(step(model(tmp_path, hidden=12), optimizer="muon"))
    matrix = np.arange(1., 193.).reshape(12, 16)
    matrix /= np.linalg.norm(matrix)
    for iteration in range(2):
        suffix = f"12x16.0.{iteration}"
        polynomial = steps[f"opt.L0.mlp.gate_up.gram_polynomial.{suffix}"]
        update = steps[f"opt.L0.mlp.gate_up.iterate.{suffix}"]
        assert polynomial.vector_ops == {"mul": 288, "fma": 288}
        assert update.vector_ops == {"fma": 384}
        gram = matrix @ matrix.T
        lowered = 3.4445 * matrix + ((-4.775 * gram) + 2.0315 * (gram @ gram)) @ matrix
        expected = matrix @ (3.4445 * np.eye(16) - 4.775 * (matrix.T @ matrix)
                             + 2.0315 * np.linalg.matrix_power(matrix.T @ matrix, 2))
        np.testing.assert_allclose(lowered, expected, atol=1e-14)
        matrix = lowered
