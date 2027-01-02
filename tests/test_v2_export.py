"""Exercise local bundle publication, the fp16 merge gate, and public loading."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from typing import cast

import pytest
import torch
from s2aff import S2AFFV2
from s2aff.v2 import export
from s2aff.v2.adapters import LoRALinear
from s2aff.v2.cascade import PRESETS, Prediction, Preset
from s2aff.v2.export import merge_parity
from s2aff.v2.io import digest, write_rows
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
from v2_fixtures import TEXTS, VERSION, make_adapter


@pytest.fixture(scope="module")
def sources(bundle, tmp_path_factory):
    root = tmp_path_factory.mktemp("export_inputs")
    for i in (16, 17):
        make_adapter(bundle, root / f"q{i}.pt", 20261200 + i, bidir=i == 16)
    (root / "v2/data").mkdir(parents=True)
    write_rows(
        root / "v2/data/t2_dev.jsonl",
        ({"id": f"t{i}", "string": f"{TEXTS[i % 3]} {i}"} for i in range(3278)),
    )
    (root / "temperatures.json").write_text(json.dumps({"mmbert": 1, "qwen": 2, "qwen_pair": 0.5}))
    return root


@pytest.fixture
def options(bundle, sources, tmp_path):
    return argparse.Namespace(
        bench=sources,
        models=bundle.parent / "models",
        retriever=bundle / "retriever.pt",
        retriever_sha256=digest(bundle / "retriever.pt"),
        release=bundle.parent / "release",
        mm=bundle / "mmbert.pt",
        qwen=[sources / "q16.pt", sources / "q17.pt"],
        temperatures=sources / "temperatures.json",
        device="cpu",
        out=tmp_path / "bundle",
    )


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
)
def test_export_cli_round_trip(options, device, monkeypatch, capsys, caplog):
    options.device = device
    monkeypatch.chdir(options.out.parent)
    options.out = options.out.relative_to(options.out.parent)
    argv = ["s2aff.v2.export"]
    for name, value in vars(options).items():
        for arg in value if isinstance(value, list) else [value]:
            argv.extend(["--" + name.replace("_", "-"), str(arg)])
    monkeypatch.setattr(sys, "argv", argv)
    with caplog.at_level("INFO", logger=export.__name__):
        export.main()
    assert "Balanced merged FP16 flips=0/200 max_probability_delta=" in caplog.text
    assert "routed=200. Accurate routed=200 second_reader=200" in caplog.text
    report = json.loads(capsys.readouterr().out)
    root = options.out
    path = root / "manifest.json"
    manifest = json.loads(path.read_bytes())
    assert report["manifest_sha256"] == digest(path)
    assert report["verification"] == manifest["verification"]
    assert manifest["ror_version"] == VERSION
    assert manifest["tau"] == 0.5 and manifest["cards"] == "qcards-v2.1@96"
    assert manifest["retriever_precision"] == "fp32+bf16"
    assert manifest["shared_name_guard"]["keys"] == 1
    assert json.loads((root / "shared_names.json").read_bytes()) == ["scu"]
    assert manifest["files"] == {
        p.relative_to(root).as_posix(): digest(p) for p in root.rglob("*") if p.is_file() and p != path
    }
    assert manifest["files"]["retriever.pt"] == options.retriever_sha256
    assert not list(root.rglob("*.safetensors")) and not list(root.rglob("t2_dev.jsonl"))
    check = report["verification"]
    assert (check["rows"], check["k"], check["seed"], check["device"]) == (200, 12, 0, device)
    assert set(check["readers"]) == {"qwen.pt", "qwen2.pt", "qwen_pair"}
    for result in check["readers"].values():
        assert (result["flips"], result["rows"], result["merge"], result["serving"]) == (0, 200, "fp32", "fp16")
    assert manifest["routing_sharpen"] == {"balanced": 1.5, "accurate": 1.1}
    assert manifest["routed_blend_weight"] == {"balanced": 0.25, "accurate": 0}
    assert manifest["second_reader_band"] == [0.1, 0.9]
    assert manifest["version"] == "2.1.0"
    assert manifest["shared_name_guard"]["rule"] == "guard-v3/shared-amp"
    assert manifest["shared_qwen_base"] == "qwen_base.pt"
    assert manifest["qwen_bases"] == ["models/Qwen3-4B-Base"] * 2
    assert all(
        t.dtype == torch.float16 for t in torch.load(root / "qwen_base.pt", weights_only=True)["encoder"].values()
    )
    for adapter, name in zip(options.qwen, ("qwen.pt", "qwen2.pt"), strict=True):
        assert check["readers"][name]["adapter_sha256"] == digest(adapter)
        saved = torch.load(root / name, weights_only=True, map_location="cpu")
        assert set(saved) == {"config", "adapter"}
        source = torch.load(adapter, weights_only=True)["adapter"]
        assert saved["adapter"].keys() == source.keys()
        for key, value in saved["adapter"].items():
            assert value.dtype == (torch.float32 if key.startswith("head.") else torch.float16)
            assert torch.equal(source[key].to(value.dtype), value)
    for preset in cast(tuple[Preset, ...], PRESETS):
        with S2AFFV2.from_pretrained(root, preset, device=device, manifest_sha256=report["manifest_sha256"]) as model:
            answers = model.predict(TEXTS)
            assert answers == [model.predict(t) for t in TEXTS]
            assert all(r.ror_version == VERSION and r.preset == preset for r in answers)
            assert [bool(r.ror_ids) for r in answers] == [True, True, False]
            guarded = model.predict(["SCU", "SCU, London", "The SCU.", "SCU"])
            assert guarded == [model.predict(t) for t in ("SCU", "SCU, London", "The SCU.", "SCU")]
            assert guarded[0] == guarded[2] == guarded[3]
            assert guarded[0].ror_ids == guarded[0].probabilities == []
            assert guarded[1].ror_ids
        with S2AFFV2.from_pretrained(root, preset, device=device, shared_name_guard=False) as unguarded:
            raw = unguarded.predict(["SCU", "SCU, London"])
            assert raw[0].ror_ids and raw[0].probabilities
            assert raw[0].routed == guarded[0].routed
            assert raw[1] == guarded[1]
    with pytest.raises(FileExistsError):
        export.run(options)
    assert digest(path) == report["manifest_sha256"]


@pytest.mark.parametrize("pair_only", [False, True])
def test_export_does_not_publish_on_answer_flip(options, monkeypatch, pair_only):
    class Constant:
        def __init__(self, p):
            self.p = p

        def score(self, texts, lists):
            return [[self.p] * len(ids) for ids in lists]

    # For the second case neither individual answer set changes, but the mean crosses tau.
    values = iter([0.9, 0.2, 0.6, 0.3] if pair_only else [0.9, 0.2, 0.4])
    monkeypatch.setattr(export, "fp16_qwen", lambda *a, **kw: Constant(next(values)))
    monkeypatch.setattr(export, "Scorer", lambda *a, **kw: Constant(next(values)))
    with pytest.raises(ValueError, match=("qwen_pair" if pair_only else "qwen.pt") + ": 200/200"):
        export.run(options)
    assert not list(options.out.parent.iterdir())


@pytest.mark.parametrize(
    "reference,paired,merged,reason",
    [
        (0.499986, 0.499993, 0.500006, "Balanced .*merged"),
        (0.64, 0.64, 0.68, "Balanced answers changed after blending"),
        (0.91, 0.89, 0.91, "Accurate routing"),
    ],
)
def test_export_checks_merged_and_gated_serving_decisions(
    options, monkeypatch, tmp_path, reference, paired, merged, reason
):
    """Use controlled scores on real reader shapes so rounding on different CPUs cannot mask a flip."""

    class Constant:
        def __init__(self, probability):
            self.probability = probability

        def score(self, texts, lists):
            return [[self.probability] * len(ids) for ids in lists]

    def serving(reader, *args, **kwargs):
        if not reader.bidir:
            return Constant(0.8)
        if any(isinstance(layer, LoRALinear) for layer in reader.modules()):
            return Constant(paired)
        return Constant(merged)

    state = torch.load(options.mm, weights_only=True)
    state["model"]["head.bias"].fill_(-2)
    options.mm = tmp_path / "mm.pt"
    torch.save(state, options.mm)
    monkeypatch.setattr(
        export, "fp16_qwen", lambda base, table, path, device: Constant(reference if path == options.qwen[0] else 0.8)
    )
    monkeypatch.setattr(export, "Scorer", serving)
    with pytest.raises(ValueError, match=reason):
        export.run(options)
    assert not options.out.exists()


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_reject_nonfinite_mmbert_weights(options, tmp_path, value):
    state = torch.load(options.mm, weights_only=True)
    state["model"]["head.bias"].fill_(value)
    options.mm = tmp_path / "bad.pt"
    torch.save(state, options.mm)
    with pytest.raises(ValueError, match="Nonfinite weights in mmbert.pt"):
        export.run(options)
    assert not options.out.exists()


def test_export_rejects_randomly_initialized_qwen_projection(options, tmp_path):
    # Safetensors may keep the source memory-mapped on Windows. Write a distinct file.
    weights = "Qwen3-4B-Base/model.safetensors"
    state = load_file(options.models / weights)
    del state["layers.0.self_attn.q_proj.weight"]
    options.models = shutil.copytree(
        options.models, tmp_path / "models", ignore=shutil.ignore_patterns("*.safetensors")
    )
    save_file(state, options.models / weights, metadata={"format": "pt"})
    with pytest.raises(ValueError, match=r"Qwen.*q_proj"):
        export.run(options)
    assert not options.out.exists()


@pytest.mark.parametrize("name", ["mmBERT-base", "Qwen3-4B-Base"])
def test_reject_out_of_bounds_token_absent_from_sample(options, tmp_path, name):
    options.models = shutil.copytree(options.models, tmp_path / "models")
    path = options.models / name
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.add_tokens(["Unseenword"])
    tokenizer.save_pretrained(path)
    with pytest.raises(ValueError, match="token.*embedding"):
        export.run(options)
    assert not options.out.exists()


@pytest.mark.parametrize("location", ["checkpoint", "config", "step"])
def test_export_rejects_training_payloads_in_copied_weights(options, tmp_path, location):
    state = torch.load(options.mm, weights_only=True)
    payload = {"training_rows": ["private affiliation"], "optimizer": {"step": 8}}
    if location == "step":
        state["step"] = payload
    else:
        (state if location == "checkpoint" else state["config"]).update(payload)
    options.mm = tmp_path / "bad.pt"
    torch.save(state, options.mm)
    with pytest.raises(ValueError, match="checkpoint"):
        export.run(options)
    assert not options.out.exists()


def test_export_preserves_certified_metadata_but_rejects_embedded_rows(options, tmp_path):
    model = torch.load(options.retriever, weights_only=True)
    model["step"] = 3387
    model["config"].update(spec={"revision": "a" * 40}, train_shas={"train.jsonl": "c" * 64}, list_sizes=(8, 12))
    path = tmp_path / "test.pt"
    base = options.models / "specter3-base"
    torch.save(model, path)
    before = digest(path)
    export._check_model(path, base)
    assert digest(path) == before
    model["config"]["train_shas"]["train.jsonl"] = ["private affiliation"]
    torch.save(model, path)
    with pytest.raises(ValueError, match="checkpoint"):
        export._check_model(path, base)


@pytest.mark.parametrize("file", ["config.json", "tokenizer.json"])
def test_export_rejects_different_embedding_snapshot(options, tmp_path, file):
    options.models = shutil.copytree(options.models, tmp_path / "models")
    path = options.models / "specter3-base" / file
    info = json.loads(path.read_bytes())
    if file == "tokenizer.json":
        vocab = info["model"]["vocab"]
        vocab["North"], vocab["South"] = vocab["South"], vocab["North"]
    else:
        info["rope_theta"] = 123456
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="snapshot differs"):
        export.run(options)
    assert not options.out.exists()


def test_export_uses_only_registry_guard_and_public_dev_path(options, tmp_path, bundle):
    options.bench = tmp_path / "v2_data"
    (options.bench / "dev").mkdir(parents=True)
    shutil.copyfile(options.temperatures.parent / "v2/data/t2_dev.jsonl", options.bench / "dev/t2_dev.jsonl")
    options.release = bundle / "registry"
    export.run(options)
    assert digest(options.out / "shared_names.json") == digest(bundle / "shared_names.json")
    changed = shutil.copytree(options.release, tmp_path / "changed")
    (changed / "shared_names.json").write_text("[]")
    options.release = changed
    options.out = tmp_path / "bad"
    with pytest.raises(ValueError, match="shared-name guard"):
        export.run(options)
    assert not options.out.exists()


@pytest.mark.parametrize("error", ["pin", "weights", "duplicate", "full", "order", "single", "third", "temperatures"])
def test_reject_invalid_inputs_before_publication(options, error):
    if error == "pin":
        options.retriever_sha256 = "0" * 64
    elif error == "weights":
        options.retriever = options.mm
    elif error == "duplicate":
        options.qwen = options.qwen[:1] * 2
    elif error == "full":
        options.qwen[0] = options.mm
    elif error == "order":
        options.qwen.reverse()
    elif error == "single":
        options.qwen.pop()
    elif error == "third":
        options.qwen.append(options.qwen[0])
    else:
        options.temperatures = options.release / "manifest.json"
    with pytest.raises(ValueError):
        export.run(options)
    assert not options.out.exists()


def test_parity_rejects_wrong_count_or_order():
    ids = [str(i) for i in range(12)]
    reference = [Prediction(ids, [0.75] * 12)] * 200
    for wrong in (reference[:-1], [Prediction(ids[::-1], [0.75] * 12)] * 200):
        with pytest.raises(ValueError, match="aligned"):
            merge_parity(reference, wrong)


@pytest.mark.parametrize(
    "changes",
    [
        {"holdout": "0/2"},
        {"smoke": 200},
        {"clean_provenance": False},
        {"base_config_sha256": "wrong"},
        {"base_tokenizer_sha256": "wrong"},
    ],
)
def test_reject_ineligible_checkpoints(options, tmp_path, changes):
    source = torch.load(options.mm, weights_only=True, map_location="cpu")
    source["config"].update(changes)
    options.mm = tmp_path / "invalid.pt"
    torch.save(source, options.mm)
    with pytest.raises(ValueError, match="checkpoint|configuration|tokenizer"):
        export.run(options)
    assert not options.out.exists()


def test_reject_changed_registry_table(options, tmp_path):
    release = tmp_path / "mismatch"
    release.mkdir()
    for name in ("index.pt", "manifest.json"):
        (release / name).write_bytes((options.release / name).read_bytes())
    (release / "ror_rich.jsonl").write_text("{}\n", encoding="utf8")
    options.release = release
    with pytest.raises(ValueError, match="checksum mismatch"):
        export.run(options)
    assert not options.out.exists()


def test_wrong_reader_in_staging_is_not_published(options):
    options.mm = options.qwen[0]
    with pytest.raises(ValueError, match="model checkpoint"):
        export.run(options)
    assert not list(options.out.parent.iterdir())


def test_dev_reader_requires_complete_unique_ids(tmp_path):
    path = tmp_path / "v2/data/t2_dev.jsonl"
    path.parent.mkdir(parents=True)
    write_rows(path, [{"id": "1", "string": "North"}])
    with pytest.raises(ValueError, match="Incomplete"):
        export.inputs(tmp_path)
    write_rows(path, [{"id": "1", "string": "North"}] * 3278)
    with pytest.raises(ValueError, match="duplicate"):
        export.inputs(tmp_path)


@pytest.mark.parametrize("field,value", [("smoke", True), ("holdout", "1/2")])
def test_retriever_eligibility_precedes_index_loading(options, monkeypatch, tmp_path, field, value):
    source = torch.load(options.retriever, weights_only=True)
    source["config"][field] = value
    options.retriever = tmp_path / "bad.pt"
    torch.save(source, options.retriever)
    options.retriever_sha256 = digest(options.retriever)
    release = shutil.copytree(options.release, tmp_path / "changed")
    manifest = json.loads((release / "manifest.json").read_bytes())
    manifest["checkpoint_sha256"] = options.retriever_sha256
    (release / "manifest.json").write_text(json.dumps(manifest))
    options.release = release
    monkeypatch.setattr(export.Index, "load", lambda *a: pytest.fail("Loaded ineligible checkpoint"))
    with pytest.raises(ValueError, match="serving checkpoint"):
        export.run(options)
    assert not options.out.exists()
