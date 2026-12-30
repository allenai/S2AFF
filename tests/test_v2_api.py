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
from s2aff.v2 import adapters, serving
from s2aff.v2.api import AffiliationResult
from s2aff.v2.cascade import PRESETS, Prediction
from s2aff.v2.io import digest
from s2aff.v2.reader import Scorer
from s2aff.v2.retriever import Index
from v2_fixtures import TEXTS, VERSION, make_adapter, write_manifest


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
            scores = [expected] * k
            if preset == "balanced":
                scores[:8] = [1 / (1 + math.exp(-0.75))] * 8
            assert result.probabilities == pytest.approx(scores)
            assert result.routed == (preset in ("accurate", "balanced"))
            assert (result.preset, result.ror_version) == (preset, VERSION)
    model.close()
    with pytest.raises(RuntimeError, match="closed"):
        model.predict("North")
    with S2AFFV2.from_pretrained(str(bundle), preset, device="cpu", cuda_graphs=False) as eager:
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
        ({"version": "2.0.1"}, "version"),
        ({"qwen_bases": ["models/Qwen3-4B-Base", "models/other"]}, "qwen_bases"),
        ({"shared_qwen_base": None}, "shared_qwen_base"),
        ({"routed_blend_weight": 0.0}, "routed_blend_weight"),
        ({"routing_sharpen": {"balanced": 1.5}}, "routing_sharpen"),
        ({"routing_sharpen": {"balanced": True, "accurate": 1.1}}, "routing_sharpen"),
        ({"routed_blend_weight": {"balanced": 0.25, "accurate": 2}}, "routed_blend_weight"),
        ({"second_reader_band": None}, "second_reader_band"),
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
    shutil.copyfile(bundle / "qwen2.pt", root / "qwen2.pt")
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


@pytest.mark.parametrize("preset", ["fast", "balanced"])
def test_complete_inventory_but_only_selected_readers_load(bundle, tmp_path, preset, monkeypatch):
    root = shutil.copytree(bundle, tmp_path / "copy", ignore=shutil.ignore_patterns("qwen2.pt"))
    write_manifest(root)
    with pytest.raises(ValueError, match="bundle files"):
        S2AFFV2.from_pretrained(root, preset, device="cpu")
    loaded = []
    original = torch.load

    def load(path, **kwargs):
        loaded.append(path.name)
        return original(path, **kwargs)

    monkeypatch.setattr(torch, "load", load)
    with S2AFFV2.from_pretrained(bundle, preset, device="cpu") as model:
        assert model.predict(TEXTS[0]).preset == preset
    assert "qwen2.pt" not in loaded
    assert ("qwen_base.pt" in loaded) == ("qwen.pt" in loaded) == (preset == "balanced")


def test_retired_preset_rejected(bundle):
    with pytest.raises(ValueError, match="Unknown preset"):
        S2AFFV2.from_pretrained(bundle, cast(Any, "single_qwen"), device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available() or transformers.__version__ != "4.57.6", reason="CUDA graph stack")
def test_public_unpacked_cuda_is_eager(bundle):
    texts = TEXTS + [TEXTS[0]]
    with S2AFFV2.from_pretrained(bundle, "accurate", device="cuda:0", cuda_graphs=False) as eager:
        expected = eager.predict(texts)
    with S2AFFV2.from_pretrained(bundle, "accurate", device="cuda:0") as model:
        assert model.predict(texts) == expected == [model.predict(t) for t in texts]
        assert model._pipeline is not None
        pipeline = model._pipeline
        stages = [pipeline.retriever, pipeline.fast, *pipeline.qwen]
        assert all(serving.captured_shapes(cast(Any, s)) == 0 for s in stages)
    assert all(serving.captured_shapes(cast(Any, s)) == 0 for s in stages)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
)
def test_adapter_and_nonconstant_scores(bundle, tmp_path, device):
    """Run a nontrivial LoRA merge through both live loading paths without training."""
    root = shutil.copytree(bundle, tmp_path / "adapter")
    make_adapter(bundle, root / "qwen.pt", 20261216)
    write_manifest(root)
    texts = [*TEXTS, "South City " * 80, TEXTS[0]]
    with S2AFFV2.from_pretrained(root, "balanced", device=device, cuda_graphs=False) as eager:
        expected = eager.predict(texts)
        assert len(set(expected[0].probabilities)) > 1
        assert expected == [eager.predict(t) for t in texts]
    with S2AFFV2.from_pretrained(root, "balanced", device=device, cuda_graphs=True) as model:
        assert model.predict(texts) == expected == [model.predict(t) for t in texts]
        assert model._pipeline is not None
        qwen = model._pipeline.qwen[0]
        assert isinstance(qwen, Scorer)
        assert not any(isinstance(layer, adapters.LoRALinear) for layer in qwen.reader.modules())
        assert serving.captured_shapes(qwen) == 0


def test_manifest_rejects_ambiguous_keys_and_external_shards(bundle, tmp_path, monkeypatch):
    root = shutil.copytree(bundle, tmp_path / "copy")
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("Deserialized unverified weights"))
    path = root / "manifest.json"
    path.write_text('{"tau": 0.51, "tau": 0.50}', encoding="utf8")
    with pytest.raises(ValueError, match="Duplicate"):
        S2AFFV2.from_pretrained(root)
    index = root / "models/Qwen3-4B-Base/model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"x": "../unverified.safetensors"}}), encoding="utf8")
    write_manifest(root)
    with pytest.raises(ValueError, match="shard"):
        S2AFFV2.from_pretrained(root)


@pytest.mark.parametrize(
    "change",
    [
        {"model": "qwen3-4b"},
        {"cards": "qcards"},
        {"readout": "slots"},
        {"card_tokens": 64},
        {"bidir": False, "readout": "slots"},
        {"base_config_sha256": "bad"},
        {"adapter_rank": True},
        {"adapter_alpha": float("inf")},
        {"adapter_dropout": 1.0},
    ],
)
def test_invalid_shared_checkpoint_is_rejected(bundle, tmp_path, change):
    root = shutil.copytree(bundle, tmp_path / "invalid")
    path = root / "qwen.pt"
    state = torch.load(path, weights_only=True)
    state["config"].update(change)
    torch.save(state, path)
    write_manifest(root)
    with pytest.raises(ValueError, match="checkpoint|adapter|backbone|LoRA"):
        S2AFFV2.from_pretrained(root, "accurate", device="cpu")


def test_reader_boundaries_and_permutation_invariance(bundle):
    from s2aff.v2.reader import Inputs

    with S2AFFV2.from_pretrained(bundle, "accurate", device="cpu") as model:
        pipe = model._pipeline
        assert pipe is not None
        records = pipe.retriever.search(TEXTS, 12, rr=True)
        for scorer in (pipe.fast, *pipe.qwen):
            assert isinstance(scorer, Scorer)
            builder = scorer.builder
            assert len(builder.bodies(["University " * 150])[0]) == 96
            k = 8 if scorer is pipe.fast else 12
            lists = [ids[:k] for ids in records]
            row = Inputs(builder, [{"string": TEXTS[0], "candidates": lists[0]}]).pack(0)
            assert len(row.ends) == k and row.ends[-1] == len(row.tokens) - 1
            assert all(row.tokens[j] == builder.sep for j in row.ends)
            if scorer is pipe.qwen[1]:
                slots = [t for mark in builder.marks[:k] for t in (*mark, builder.sep)]
                assert row.tokens[-len(slots) :] == slots
            scorer._fixed_shapes = True
            expected = scorer.score(TEXTS, lists)
            assert expected == scorer.score(TEXTS[::-1], lists[::-1])[::-1]
            assert expected == [scorer.score([text], [ids])[0] for text, ids in zip(TEXTS, lists, strict=True)]
