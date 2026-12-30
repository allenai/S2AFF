"""Shared Qwen dispatch, attention direction and packed CUDA kernels."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from s2aff.v2 import _bundle, _packed, adapters, qcards
from s2aff.v2.reader import QWEN, ListInput, Reader, Scorer
from transformers import Qwen3Config, Qwen3Model


def test_bidir_qwen_attention_and_lora_rank64_merge() -> None:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    enc = Qwen3Model(cfg)
    reader = Reader(enc, 128, pad=0)
    reader.bidir = True
    for layer in reader.encoder.layers:
        layer.self_attn.is_causal = False

    # Actual rank-64 / alpha-128 LoRA applies and merges cleanly without mutating module globals
    assert adapters.RANK == 32
    assert adapters.ALPHA == 64
    adapters.apply(reader, rank=64, alpha=128, dropout=0.0)
    assert adapters.RANK == 32
    assert adapters.ALPHA == 64
    lora_mods = [m for m in reader.modules() if isinstance(m, adapters.LoRALinear)]
    assert lora_mods and all(m.lora_A.shape[0] == 64 and m.rank == 64 and m.alpha == 128 for m in lora_mods)
    for mod in lora_mods:
        torch.nn.init.normal_(mod.lora_B, std=0.01)
    reader.eval()

    ids1 = torch.tensor([[10, 20, 30, 40, 0, 0]])
    ids2 = torch.tensor([[10, 20, 30, 99, 0, 0]])
    ids3 = torch.tensor([[10, 20, 30, 40, 88, 77]])
    mask = torch.tensor([[True, True, True, True, False, False]])
    pos = torch.tensor([0, 1, 2, 3])

    from s2aff.v2.reader import _Tensors

    with torch.no_grad():
        out1_before = reader._run(_Tensors(ids1, mask, pos))
        out2_before = reader._run(_Tensors(ids2, mask, pos))
        out3_before = reader._run(_Tensors(ids3, mask, pos))
        # Future token affects earlier token (bidirectional), pad tokens do not
        assert (out1_before[0] - out2_before[0]).abs().item() > 1e-4
        assert (out1_before[0] - out3_before[0]).abs().item() == 0.0

        adapters.merge(reader)
        out1_after = reader._run(_Tensors(ids1, mask, pos))
        assert torch.allclose(out1_before, out1_after, atol=1e-5)


def test_long_input_exceeds_1024_tokens_without_truncation(bundle: Path) -> None:
    table = qcards.Table(bundle / "registry/ror_rich.jsonl")
    [(reader, builder)] = Reader.load_shared(
        bundle / _bundle.QWEN_BASE, bundle / "qwen_base.pt", table, [bundle / "qwen.pt"], "cpu", fp16=False
    )
    scorer = Scorer(reader, builder, "cpu", fp16=False, budget=1024, size=8)
    ids = list(table.meta.keys())[:12]
    long_text = " ".join(f"Department_{i} of Research" for i in range(400))
    # Packed sequence exceeds 1024 tokens; must fall back to singleton wide bucket without crashing
    scores = scorer.score([long_text], [ids])
    assert len(scores) == 1 and len(scores[0]) == len(ids)
    assert all(0.0 <= p <= 1.0 for p in scores[0])


def test_fp8_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    from s2aff.v2 import _packed, serving

    # 1. FP8 availability checks: CPU returns False, S2AFF_QWEN_FP8=0 forces False
    assert _packed.fp8_available(torch.device("cpu")) is False
    monkeypatch.setenv("S2AFF_QWEN_FP8", "0")
    assert _packed.fp8_available(torch.device("cuda")) is False

    # 2. Per-channel FP8 weight quantization produces exact col-major [K, N] + [1, N] fp32 scale
    torch.manual_seed(0)
    w = torch.randn(32, 64, dtype=torch.float32) * 0.25
    wq_t, sb = _packed._quant_weight_fp8_colwise(w)
    assert wq_t.shape == (64, 32) and wq_t.dtype == torch.float8_e4m3fn
    assert wq_t.stride() == (1, 64)
    assert sb.shape == (1, 32) and sb.dtype == torch.float32
    recon = (wq_t.float() * sb).t()
    assert (recon - w).abs().mean().item() / w.abs().mean().item() < 0.05

    # 3. serving.cuda_graphs cleanly skips dynamic packed stages without .static (e.g. PackedQwen)
    class _FakeDynamicPacked:
        pass

    class _FakeStage:
        _packed = _FakeDynamicPacked()

    fake = _FakeStage()
    with serving.cuda_graphs(fake):  # type: ignore[arg-type]
        assert not hasattr(fake._packed, "graph")
        assert serving.captured_shapes(fake) == 0  # type: ignore[arg-type]


def test_adapter_sharing_and_single_merge(bundle: Path, tmp_path: Path) -> None:
    from v2_fixtures import make_adapter

    table = qcards.Table(bundle / "registry/ror_rich.jsonl")
    base_dir, base_pt = bundle / _bundle.QWEN_BASE, bundle / "qwen_base.pt"
    ckpt1 = tmp_path / "first.pt"
    make_adapter(bundle, ckpt1, seed=83)
    [(r_single, _)] = Reader.load_shared(base_dir, base_pt, table, [ckpt1], "cpu", fp16=False)
    assert not any(isinstance(m, adapters.LoRALinear) for m in r_single.modules())

    [(r_pair0, _), (r_pair1, _)] = Reader.load_shared(
        base_dir, base_pt, table, [ckpt1, bundle / "qwen2.pt"], "cpu", fp16=False
    )
    assert any(isinstance(m, adapters.LoRALinear) for m in r_pair0.modules())
    assert r_pair0.encoder.layers[0].self_attn.q_proj.base.weight.data_ptr() == (
        r_pair1.encoder.layers[0].self_attn.q_proj.base.weight.data_ptr()
    )

    from s2aff.v2.reader import _Tensors

    ids = torch.tensor([[2, 3, 2, 0]])
    mask = torch.tensor([[True, True, True, False]])
    pos = torch.tensor([0, 1, 2])
    with torch.no_grad():
        y_single = r_single._run(_Tensors(ids, mask, pos))
        y_pair = r_pair0._run(_Tensors(ids, mask, pos))
    assert (y_single - y_pair).abs().max().item() < 1e-5


needs_fast = pytest.mark.skipif(
    not torch.cuda.is_available() or _packed.unavailable(torch.device("cuda")) is not None,
    reason="requires CUDA with Triton and FlashAttention",
)
needs_fp8 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9), reason="requires SM89+"
)


def test_bf16_guard_checks_target_device(monkeypatch: pytest.MonkeyPatch) -> None:
    from s2aff.v2 import serving
    from test_v2_fast_mode import record_devices

    active = record_devices(monkeypatch)

    def check(*, including_emulation: bool) -> bool:
        assert not including_emulation
        return active == [torch.device("cuda:1")]

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", check)
    assert not serving._supports_bf16(torch.device("cpu"))
    assert not serving._supports_bf16(torch.device("cuda:0"))
    assert serving._supports_bf16(torch.device("cuda:1"))
    assert not active


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
@torch.inference_mode()
def test_cuda_retriever_no_bf16_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    from s2aff.v2 import retriever

    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        use_cache=False,
    )
    model = retriever.Retriever(Qwen3Model(cfg), 0).cuda().eval()
    ids = torch.arange(16, device="cuda")[None]
    mask = torch.ones_like(ids, dtype=torch.bool)
    observed = []
    model.encoder.register_forward_pre_hook(lambda *_: observed.append(torch.is_autocast_enabled("cuda")))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *, including_emulation: False)
    eager = model(ids, mask)
    assert observed == [False]
    assert eager.dtype == torch.float32 and torch.isfinite(eager).all()


@pytest.mark.parametrize("failure", ["unsupported", "oom", "compile", "nan", "both", "none"])
def test_shared_warmup_is_atomic(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    from test_v2_fast_mode import Stage, fake_enable

    stages = fake_enable(monkeypatch)
    for i in range(2):
        reader = Stage(encoder=torch.nn.Linear(2, 2), index=i)
        stages.qwen.append(Stage(_packed=None, device=stages.fast.device, reader=reader))
    events = []

    class Pack:
        budget = length = 32
        slots = 2
        device = stages.fast.device

        def __init__(self, reader, *, use_fp8):
            self.encoder, self.index, self.use_fp8 = reader.encoder, reader.index, use_fp8
            events.append(("build", self.index, use_fp8))
            if self.index and use_fp8 and failure == "oom":
                raise torch.cuda.OutOfMemoryError

        def forward(self, *args):
            events.append(("warm", self.index, self.use_fp8))
            if self.index and (self.use_fp8 or failure == "both"):
                if failure in ("compile", "both"):
                    raise RuntimeError("compile failed")
                if failure == "nan":
                    return torch.tensor([float("nan")])
            return torch.zeros(1)

        def release_replaced_weights(self):
            events.append(("release", self.index, self.use_fp8))

    if failure == "unsupported":
        monkeypatch.setattr(
            _packed, "fusable", lambda enc: "unsupported" if enc is stages.qwen[1].reader.encoder else None
        )
    monkeypatch.setattr(_packed, "fp8_available", lambda _: True)
    monkeypatch.setattr(_packed, "PackedQwen", Pack)
    assert _packed.enable(stages.index, stages.fast, stages.qwen)
    assert stages.fast._packed is not None and stages.index._packed is not None
    if failure == "unsupported":
        assert events == []
    if failure == "none":
        assert events == [(op, i, True) for op in ("build", "warm", "release") for i in range(2)]
        assert all(q._packed.use_fp8 for q in stages.qwen)
        return
    assert not any(op == "release" for op, *_ in events)
    if failure in ("unsupported", "both"):
        assert all(q._packed is None for q in stages.qwen)
        return
    assert events[-4:] == [(op, i, False) for op in ("build", "warm") for i in range(2)]
    assert all(not q._packed.use_fp8 for q in stages.qwen)
    encoder = stages.qwen[1].reader.encoder
    encoder.load_state_dict(encoder.state_dict())
    assert all(q._packed is None for q in stages.qwen)


@needs_fast
@torch.inference_mode()
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_packed_norm_rope_and_head(dtype: torch.dtype) -> None:
    from s2aff.v2 import _packed_kernels as kernels

    torch.manual_seed(78)
    x = torch.randn(17, 2560, device="cuda", dtype=dtype)
    weight = torch.rand(2560, device="cuda", dtype=torch.float16)
    eps = 1e-6

    def norm(t):
        return (t.float() * torch.rsqrt(t.float().square().mean(-1, keepdim=True) + eps)).to(t.dtype)

    if dtype == torch.float16:
        torch.testing.assert_close(kernels.rms_fp16(x, weight, eps), norm(x) * weight, atol=0.002, rtol=0.002)
    ends = torch.tensor([6, 0, 16, 6], device="cuda", dtype=torch.int32)
    hw = torch.randn(1, 2560, device="cuda") * 0.01
    for bias in (None, torch.tensor([0.25], device="cuda")):
        y = kernels.rms_head(x, ends, weight, hw, bias, eps)
        expected = torch.nn.functional.linear((norm(x[ends].half()) * weight).float(), hw, bias).flatten()
        torch.testing.assert_close(y, expected, atol=0.0005, rtol=0.001)
        assert torch.equal(y[:1], kernels.rms_head(x, ends[:1], weight, hw, bias, eps))
        assert kernels.rms_head(x, ends[:0], weight, hw, bias, eps).shape == (0,)
    qkv = torch.randn(17, 48, 128, device="cuda", dtype=dtype)
    q, k, v = qkv.clone().split([32, 8, 8], dim=1)
    angle = torch.randn(17, 64, device="cuda").repeat(1, 2)
    cos, sin = angle.cos().to(dtype), angle.sin().to(dtype)
    wq, wk = weight[:128], weight[128:256]
    kernels.qwen_rope_packed(qkv, cos, sin, wq, wk, eps, 32)
    assert torch.equal(qkv[:, 40:], v)
    for a, w, got in ((q, wq, qkv[:, :32]), (k, wk, qkv[:, 32:40])):
        z = norm(a) * w
        left, right = z.chunk(2, -1)
        ref = z * cos[:, None] + torch.cat([-right, left], -1) * sin[:, None]
        torch.testing.assert_close(got, ref.to(dtype), atol=0.004, rtol=0.01)
    pair = torch.randn(5, 2 * 9728, device="cuda", dtype=torch.float16)
    gate, up = pair.chunk(2, -1)
    torch.testing.assert_close(kernels.silu_mul_fp16(pair), torch.nn.functional.silu(gate) * up, atol=0.002, rtol=0.002)
    for fn, args in (
        (kernels.rms_fp16, (x.half().T, weight, eps)),
        (kernels.rms_fp8, (x.T, weight, eps)),
        (kernels.qwen_rope_packed, (qkv, cos.T, sin, wq, wk, eps, 32)),
        (kernels.rms_head, (x, ends[::2], weight, hw, None, eps)),
        (kernels.silu_mul_fp16, (pair[:, ::2],)),
        (kernels.silu_mul_fp8, (pair[:, ::2],)),
        (kernels.quant_fp8, (x.T,)),
    ):
        with pytest.raises(ValueError, match="contiguous"):
            fn(*args)


@needs_fast
@needs_fp8
@torch.inference_mode()
def test_cuda_packed_fp8_kernels_and_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    from s2aff.v2 import _packed_kernels as kernels

    monkeypatch.setattr(_packed, "_FP8_CHECKED", {})
    monkeypatch.setenv("S2AFF_QWEN_FP8", "1")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(81)
    before = torch.cuda.get_rng_state()
    assert _packed.fp8_available(device)
    assert torch.equal(before, torch.cuda.get_rng_state())
    x = torch.randn(137, 2560, device=device, dtype=torch.bfloat16)
    x[1].zero_()
    w = torch.rand(2560, device=device, dtype=torch.float16)
    pair = torch.randn(7, 19456, device=device, dtype=x.dtype)
    gate, up = pair.chunk(2, -1)
    ref = torch.nn.functional.silu(gate) * up
    rms = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
    a, sa = kernels.quant_fp8(x)
    for (q, s), expected in (
        ((a, sa), x),
        (kernels.rms_fp8(x, w, 1e-6), rms.float() * w),
        (kernels.silu_mul_fp8(pair), ref),
    ):
        assert q.dtype == torch.float8_e4m3fn and s.shape == (len(q), 1) and (s > 0).all()
        assert (q.float() * s - expected.float()).norm() < 0.04 * expected.float().norm()
    # An identity product has no reduction error. Check both scale axes,
    # the partial M tile and fused residual addition exactly.
    eye = torch.eye(64, device=device).to(torch.float8_e4m3fn)
    exact_a = a[:, :64].contiguous()
    rows = torch.arange(137, device=device).float().remainder(4)[:, None] + 1
    cols = torch.arange(64, device=device).float().remainder(8)[None, :] + 1
    truth = exact_a.float() * rows * cols
    assert torch.equal(kernels.fp8_mm(exact_a, eye, rows, cols), truth.bfloat16())
    residual = torch.ones_like(truth, dtype=torch.bfloat16)
    kernels.fp8_mm(exact_a, eye, rows, cols, out=residual, add_out=True)
    assert torch.equal(residual, (truth + 1).bfloat16())

    def check_product(got: torch.Tensor, ref: torch.Tensor) -> None:
        # Tensor-core accumulation differs from fp32, especially near cancellation.
        # Bound absolute error near zero and overall relative L2 error separately.
        torch.testing.assert_close(got.float(), ref, rtol=0.008, atol=0.008)
        assert (got.float() - ref).norm() < 0.004 * ref.norm()

    for n in (64, 128, 256):
        b, sb = _packed._quant_weight_fp8_colwise(torch.randn(n, 2560, device=device) * 0.02)
        expected = (a.float() @ b.float()) * (sa * sb)
        actual = kernels.fp8_mm(a, b, sa, sb)
        check_product(actual, expected)
        assert torch.equal(kernels.fp8_mm(a[-1:], b, sa[-1:], sb), actual[-1:])
        out = torch.ones_like(actual)
        assert kernels.fp8_mm(a, b, sa, sb, out=out, add_out=True) is out
        check_product(out, expected + 1)
        empty = kernels.fp8_mm(a[:0], b, sa[:0], sb)
        assert empty.shape == (0, n) and empty.dtype == torch.bfloat16 and empty.device == device
    for i, invalid in enumerate(
        (
            [a.float(), a.cpu(), a.T.contiguous().T],
            [b.half(), b.cpu()],
            [sa[:-1], sa.half(), sa.cpu(), sa.repeat(1, 2)[:, 0]],
            [sb[:, :-1], sb.half(), sb.cpu()],
        )
    ):
        for bad in invalid:
            args = [a, b, sa, sb]
            args[i] = bad
            with pytest.raises(ValueError):
                kernels.fp8_mm(*args)
    for bad in (out[:-1], out.half(), out.cpu(), out.T.contiguous().T, None):
        with pytest.raises(ValueError):
            kernels.fp8_mm(a, b, sa, sb, out=bad, add_out=True)


def _qwen4b_reader(*, bidir: bool) -> Reader:
    torch.manual_seed(42)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=2560,
        intermediate_size=9728,
        num_hidden_layers=1,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        use_cache=False,
        attn_implementation="sdpa",
    )
    reader = Reader(Qwen3Model(cfg), 2560, pad=0)
    reader.bidir = bidir
    reader.encoder.layers[0].self_attn.is_causal = not bidir
    if bidir:
        adapters.apply(reader, rank=8, alpha=16, dropout=0)
        for module in reader.modules():
            if isinstance(module, adapters.LoRALinear):
                torch.nn.init.normal_(module.lora_B, std=0.005)
                module.fold_scale()
    reader.encoder.half()
    return reader.cuda().eval()


@needs_fast
@torch.inference_mode()
@pytest.mark.parametrize("bidir", [True, False])
def test_cuda_packed_qwen_reference_and_invariance(bidir: bool) -> None:
    reader = _qwen4b_reader(bidir=bidir)
    rows = [
        ListInput(i, torch.randint(1, 64, (n,)).tolist(), [0, n // 2, n - 1]) for i, n in enumerate((31, 135, 2049, 67))
    ]
    reference = torch.stack([reader([row]) for row in rows])

    def scores(pack: _packed.PackedQwen, inputs: list[ListInput]) -> dict[int, torch.Tensor]:
        results = {}
        for group, batch in pack.batches(inputs):
            values = pack.run(batch)[: batch.count].view(len(group), 3)
            for row, logits in zip(group, values, strict=True):
                results[row.index] = logits
        return results

    def invariant(pack: _packed.PackedQwen) -> torch.Tensor:
        batch = scores(pack, rows)
        shuffled = scores(pack, [rows[i] for i in (3, 2, 0, 1)])
        for row in rows:
            assert torch.equal(batch[row.index], shuffled[row.index])
            assert torch.equal(batch[row.index], scores(pack, [row])[row.index])
        return torch.stack([batch[row.index] for row in rows])

    fp16 = invariant(_packed.PackedQwen(reader))
    torch.testing.assert_close(fp16, reference, atol=0.005, rtol=0.005)
    if torch.cuda.get_device_capability() >= (8, 9):
        packed = _packed.PackedQwen(reader, use_fp8=True)
        fp8 = invariant(packed)
        assert (fp8 - fp16).norm() < 0.2 * fp16.norm()
        packed.release_replaced_weights()
        assert torch.equal(fp8, invariant(packed))
        for model in (reader, reader.encoder):
            with pytest.raises(RuntimeError, match="released FP16"):
                model.load_state_dict({}, strict=False)


@needs_fast
@torch.inference_mode()
def test_cuda_qwen_dispatch_and_graphs(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from s2aff.v2 import serving
    from test_v2_fast_mode import mmbert, specter

    monkeypatch.setenv("S2AFF_QWEN_FP8", "0")
    reader = _qwen4b_reader(bidir=True)
    scorer = Scorer(reader, SimpleNamespace(model=QWEN), "cuda", budget=1024, size=8)
    index = specter()
    fast = Scorer(mmbert(), SimpleNamespace(), "cuda")
    assert _packed.enable(index, fast, [scorer])
    with serving.cuda_graphs(index, fast, scorer):
        assert isinstance(scorer._packed, _packed.PackedQwen) and not scorer._packed.use_fp8
        assert serving.captured_shapes(scorer) == 0
        assert index._packed.graph._arena is fast._packed.graph._arena
        with pytest.raises(RuntimeError, match="already enabled"), serving.cuda_graphs(index):
            pass
        reader.load_state_dict(reader.state_dict())
        assert scorer._packed is None
    assert index._packed.graph is fast._packed.graph is None
