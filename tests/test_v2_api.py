"""End-to-end checks of the public API using only small, local serving artifacts."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from typing import Any, cast

import pytest
import torch
import transformers
from s2aff import S2AFFV2
from s2aff.v2 import adapters, qcards, serving
from s2aff.v2.api import AffiliationResult
from s2aff.v2.cascade import PRESETS, Prediction
from s2aff.v2.io import digest
from s2aff.v2.reader import QWEN, Reader, Scorer
from s2aff.v2.retriever import Index
from v2_fixtures import TEXTS, VERSION, write_manifest


def test_public_imports_are_lightweight():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, s2aff; assert 's2aff.v2' not in sys.modules; "
                "from s2aff import S2AFFV2; from s2aff.v2 import S2AFFV2 as v2; "
                "assert v2 is S2AFFV2; assert not {'torch','transformers','s2aff.model','boto3'} & sys.modules.keys()"
            ),
        ],
        check=True,
    )


@pytest.mark.parametrize("preset", PRESETS)
def test_public_cpu_parity_and_calibration(bundle, preset):
    texts = TEXTS + [TEXTS[0]]
    with S2AFFV2.from_pretrained(bundle, preset, device="cpu", cuda_graphs=True) as model:
        assert (model.preset, model.ror_version) == (preset, VERSION)
        assert model.predict([]) == []
        results = model.predict(texts)
        assert results == [model.predict(text) for text in texts]
        assert len(results) == len(texts) and results[0] == results[-1]
        assert results[0].ror_ids[0] == "https://ror.org/000000009"
        # The fast head is exactly at tau. The ensemble averages probabilities
        # before applying its own temperature to the resulting log-odds.
        expected = 1 / (1 + math.exp(-1))
        if preset == "fast":
            expected = 0.5
        if preset == "accurate":
            p = (1 / (1 + math.exp(-2)) + 1 / (1 + math.exp(1))) / 2
            expected = p**2 / (p**2 + (1 - p) ** 2)
        k = 8 if preset == "fast" else 12
        for result in results:
            assert isinstance(result, AffiliationResult)
            assert len(result.ror_ids) == len(set(result.ror_ids)) == k
            assert result.probabilities == pytest.approx([expected] * k)
            assert result.routed == (preset in ("accurate", "balanced"))
            assert (result.preset, result.ror_version) == (preset, VERSION)
    model.close()
    with pytest.raises(RuntimeError, match="closed"):
        model.predict("North")
    with S2AFFV2.from_pretrained(str(bundle), preset, device="cpu") as eager:
        assert eager.predict(texts) == results


def test_no_match_alignment_and_validation(bundle, monkeypatch):
    with S2AFFV2.from_pretrained(
        bundle, device="cpu", ror_version=VERSION, manifest_sha256=digest(bundle / "manifest.json")
    ) as model:
        assert model.preset == "balanced"
        for invalid in (None, 42, ("a",), ["a", 2]):
            with pytest.raises(TypeError, match="affiliation"):
                model.predict(cast(Any, invalid))
        values = [
            Prediction(["a", "b"], [0.01, 0]),
            Prediction(["c", "d", "e", "f"], [0.75, 0.49, 0.5, 1], routed=True),
        ]
        assert model._pipeline is not None
        monkeypatch.setattr(model._pipeline, "predict", lambda texts: [values[int(t)] for t in texts])
        assert model.predict(["0", "1"]) == [
            AffiliationResult([], [], "balanced", VERSION, False),
            AffiliationResult(["c", "e", "f"], [1 / (1 + math.sqrt(1 / 3)), 0.5, 1], "balanced", VERSION, True),
        ]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"ror_version": "v9.9-2026-12-14"}, "ror_version"),
        ({"ror_version": ""}, "ror_version"),
        ({"tau": 0.51}, "tau"),
        ({"cards": "qcards@32"}, "qcards"),
        ({"retriever_precision": "bf16"}, "fp32"),
        ({"temperatures": {"mmbert": 1}}, "temperatures"),
        ({"temperatures": {"mmbert": True, "qwen": 1}}, "temperature"),
        ({"temperatures": {"mmbert": 1, "qwen": 0}}, "temperature"),
        ({"temperatures": {"mmbert": 1, "qwen": float("nan")}}, "temperature"),
        ({"files": {"../unlisted.pt": "a" * 64}}, "bundle files"),
    ],
)
def test_metadata_checked_before_loading(bundle, tmp_path, monkeypatch, changes, message):
    root = shutil.copytree(bundle, tmp_path / "copy")
    write_manifest(root, **changes)
    monkeypatch.setattr(Index, "load", lambda *a: pytest.fail("Loaded weights before validation"))
    with pytest.raises(ValueError, match=message):
        S2AFFV2.from_pretrained(root)


@pytest.mark.parametrize(
    "file",
    ["registry/index.pt", "registry/ror_rich.jsonl", "retriever.pt", "qwen.pt", "models/mmBERT-base/tokenizer.json"],
)
def test_corruption_precedes_deserialization(bundle, tmp_path, monkeypatch, file):
    root = shutil.copytree(bundle, tmp_path / "copy")
    with (root / file).open("ab") as stream:
        stream.write(b"x")
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("Read a corrupted bundle"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        S2AFFV2.from_pretrained(root)


def test_bundle_inventory_release_and_identity(bundle, tmp_path):
    with pytest.raises(ValueError, match="preset"):
        S2AFFV2.from_pretrained(bundle, cast(Any, "auto"))
    with pytest.raises(ValueError, match="Manifest SHA-256"):
        S2AFFV2.from_pretrained(bundle, manifest_sha256="0" * 64)
    with pytest.raises(ValueError, match="ror_version"):
        S2AFFV2.from_pretrained(bundle, ror_version="wrong")
    root = shutil.copytree(bundle, tmp_path / "copy")
    (root / "models/mmBERT-base/unverified.bin").write_bytes(b"extra")
    with pytest.raises(ValueError, match="bundle files"):
        S2AFFV2.from_pretrained(root)
    shutil.copyfile(root / "qwen.pt", root / "qwen2.pt")
    write_manifest(root)
    with pytest.raises(ValueError, match="distinct"):
        S2AFFV2.from_pretrained(root, "accurate")
    registry = root / "registry/manifest.json"
    release = json.loads(registry.read_bytes())
    for key, value, msg in (
        ("checkpoint_sha256", "incorrect", "retriever checksum"),
        ("files", {}, "file checksum"),
        ("indexed", 15, "coverage"),
    ):
        registry.write_text(json.dumps({**release, key: value}), encoding="utf8")
        write_manifest(root)
        with pytest.raises(ValueError, match=msg):
            S2AFFV2.from_pretrained(root, device="cpu")


@pytest.mark.parametrize("preset", ["fast", "single_qwen"])
def test_standalone_bundles_need_only_selected_stages(bundle, tmp_path, preset):
    excluded = (
        ["qwen2.pt", "qwen.pt", "Qwen3-1.7B-Base"] if preset == "fast" else ["qwen2.pt", "mmbert.pt", "mmBERT-base"]
    )
    root = shutil.copytree(bundle, tmp_path / "copy", ignore=shutil.ignore_patterns(*excluded))
    write_manifest(root, temperatures={"mmbert" if preset == "fast" else "qwen": 1})
    with S2AFFV2.from_pretrained(root, preset, device="cpu") as model:
        assert model.predict(TEXTS[0]).preset == preset
    with pytest.raises(ValueError):
        S2AFFV2.from_pretrained(root, "balanced", device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available() or transformers.__version__ != "4.57.6", reason="CUDA graph stack")
def test_public_cuda_graphs_reuse_and_cleanup(bundle):
    texts = TEXTS + [TEXTS[0]]
    with S2AFFV2.from_pretrained(bundle, "accurate", device="cuda:0") as eager:
        expected = eager.predict(texts)
    with S2AFFV2.from_pretrained(bundle, "accurate", device="cuda:0", cuda_graphs=True) as model:
        assert model.predict(texts) == expected == [model.predict(t) for t in texts]
        assert model._pipeline is not None
        pipeline = model._pipeline
        stages = [pipeline.retriever, pipeline.fast, *pipeline.qwen]
        assert all(serving.captured_shapes(cast(Any, s)) > 0 for s in stages)
    assert all(serving.captured_shapes(cast(Any, s)) == 0 for s in stages)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
)
def test_adapter_and_nonconstant_scores(bundle, tmp_path, device):
    """Run a nontrivial LoRA merge through both live loading paths without training."""
    root = shutil.copytree(bundle, tmp_path / "adapter")
    weights = root / "qwen.pt"
    table = qcards.Table(root / "registry/ror_rich.jsonl")
    reader, _ = Reader.load(QWEN, root / "models/Qwen3-1.7B-Base", table, weights)
    generator = torch.Generator().manual_seed(20261216)
    adapters.apply(reader)
    with torch.no_grad():
        reader.head.weight.normal_(0, 0.025, generator=generator)
        for layer in reader.modules():
            if isinstance(layer, adapters.LoRALinear):
                layer.lora_B.normal_(0, 0.01, generator=generator)
    config = {
        "model": QWEN,
        "readout": "slots",
        "cards": "qcards",
        "card_tokens": 64,
        "adapter": "lora",
        "adapter_rank": adapters.RANK,
        "adapter_alpha": adapters.ALPHA,
        "adapter_dropout": adapters.DROPOUT,
    }
    torch.save({"config": config, "adapter": adapters.trainable_state(reader)}, weights)
    write_manifest(root)
    texts = [*TEXTS, "South City " * 80, TEXTS[0]]
    with S2AFFV2.from_pretrained(root, "balanced", device=device) as eager:
        expected = eager.predict(texts)
        assert len(set(expected[0].probabilities)) > 1
        assert expected == [eager.predict(t) for t in texts]
    with S2AFFV2.from_pretrained(root, "balanced", device=device, cuda_graphs=True) as model:
        assert model.predict(texts) == expected == [model.predict(t) for t in texts]
        assert model._pipeline is not None
        qwen = model._pipeline.qwen[0]
        assert isinstance(qwen, Scorer)
        assert not any(isinstance(layer, adapters.LoRALinear) for layer in qwen.reader.modules())
        if device == "cuda:0" and transformers.__version__ == "4.57.6":
            assert serving.captured_shapes(qwen) > 0


def test_manifest_rejects_ambiguous_keys_and_external_shards(bundle, tmp_path, monkeypatch):
    root = shutil.copytree(bundle, tmp_path / "copy")
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("Deserialized unverified weights"))
    path = root / "manifest.json"
    path.write_text('{"tau": 0.51, "tau": 0.50}', encoding="utf8")
    with pytest.raises(ValueError, match="Duplicate"):
        S2AFFV2.from_pretrained(root)
    index = root / "models/Qwen3-1.7B-Base/model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"x": "../unverified.safetensors"}}), encoding="utf8")
    write_manifest(root)
    with pytest.raises(ValueError, match="shard"):
        S2AFFV2.from_pretrained(root)
