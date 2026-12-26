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
from s2aff.v2 import export, qcards
from s2aff.v2.cascade import PRESETS, Prediction, Preset
from s2aff.v2.io import digest, write_rows
from s2aff.v2.predict import merge_parity
from s2aff.v2.reader import QWEN, Reader
from v2_fixtures import TEXTS, VERSION, make_adapter


@pytest.fixture(scope="module")
def sources(bundle, tmp_path_factory):
    root = tmp_path_factory.mktemp("export_inputs")
    (root / "sources/ror").mkdir(parents=True)
    shutil.copyfile(bundle.parent / f"{VERSION}-ror-data.json", root / f"sources/ror/{VERSION}-ror-data.json")
    (root / "analysis/convention").mkdir(parents=True)
    (root / "analysis/convention/company_main.tsv").write_text("# no company overrides\n")
    for i in (16, 17):
        make_adapter(bundle, root / f"q{i}.pt", 20261200 + i)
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
        models=bundle / "models",
        retriever=bundle / "retriever.pt",
        retriever_sha256=digest(bundle / "retriever.pt"),
        release=bundle / "registry",
        mm=bundle / "mmbert.pt",
        qwen=[sources / "q16.pt", sources / "q17.pt"],
        temperatures=sources / "temperatures.json",
        device="cpu",
        out=tmp_path / "bundle",
    )


@pytest.mark.parametrize(
    ("count", "device"),
    [
        (1, "cpu"),
        (2, "cpu"),
        pytest.param(2, "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")),
    ],
)
def test_export_cli_round_trip(options, count, device, monkeypatch, capsys):
    options.device = device
    options.qwen = options.qwen[:count]
    if count == 1:
        # Python 3.11 preserves relative paths in TemporaryDirectory.
        monkeypatch.chdir(options.out.parent)
        options.out = options.out.relative_to(options.out.parent)
    argv = ["s2aff.v2.export"]
    for name, value in vars(options).items():
        for arg in value if isinstance(value, list) else [value]:
            argv.extend(["--" + name.replace("_", "-"), str(arg)])
    monkeypatch.setattr(sys, "argv", argv)
    export.main()
    report = json.loads(capsys.readouterr().out)
    root = options.out
    path = root / "manifest.json"
    manifest = json.loads(path.read_bytes())
    assert report["manifest_sha256"] == digest(path)
    assert report["verification"] == manifest["verification"]
    assert manifest["ror_version"] == VERSION
    assert manifest["tau"] == 0.5 and manifest["cards"] == "qcards@64"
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
    assert set(check["readers"]) == ({"qwen.pt"} if count == 1 else {"qwen.pt", "qwen2.pt", "qwen_pair"})
    for result in check["readers"].values():
        assert (result["flips"], result["rows"], result["merge"], result["serving"]) == (0, 200, "fp32", "fp16")
    table = qcards.Table(options.release / "ror_rich.jsonl")
    for adapter, name in zip(options.qwen, ("qwen.pt", "qwen2.pt")[:count], strict=True):
        assert check["readers"][name]["adapter_sha256"] == digest(adapter)
        saved = torch.load(root / name, weights_only=True, map_location="cpu")
        assert set(saved) == {"config", "model"} and "adapter" not in saved["config"]
        expected, _ = Reader.load(QWEN, options.models / "Qwen3-1.7B-Base", table, adapter, merge=True)
        expected.encoder.half()
        assert saved["model"].keys() == expected.state_dict().keys()
        for key, tensor in expected.state_dict().items():
            assert saved["model"][key].dtype == (torch.float32 if key.startswith("head.") else torch.float16)
            assert torch.equal(saved["model"][key], tensor)
    for preset in cast(tuple[Preset, ...], PRESETS):
        if preset == "accurate" and count == 1:
            with pytest.raises(ValueError, match="bundle files"):
                S2AFFV2.from_pretrained(root, preset, device=device)
            continue
        with S2AFFV2.from_pretrained(root, preset, device=device, manifest_sha256=report["manifest_sha256"]) as model:
            answers = model.predict(TEXTS)
            assert answers == [model.predict(t) for t in TEXTS]
            assert all(r.ror_ids and r.ror_version == VERSION and r.preset == preset for r in answers)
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
    values = iter([0.9, 0.6, 0.2, 0.3] if pair_only else [0.9, 0.4])
    monkeypatch.setattr(export, "fp16_qwen", lambda *a, **kw: Constant(next(values)))
    with pytest.raises(ValueError, match=("qwen_pair" if pair_only else "qwen.pt") + ": 200/200"):
        export.run(options)
    assert not list(options.out.parent.iterdir())


@pytest.mark.parametrize("error", ["pin", "weights", "duplicate", "full", "third", "temperatures"])
def test_reject_invalid_inputs_before_publication(options, error):
    if error == "pin":
        options.retriever_sha256 = "0" * 64
    elif error == "weights":
        options.retriever = options.mm
    elif error == "duplicate":
        options.qwen = options.qwen[:1] * 2
    elif error == "full":
        options.qwen = [options.models.parent / "qwen.pt"]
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
    "changes", [{"holdout": "0/2"}, {"smoke": 200}, {"clean_provenance": False}, {"base_config_sha256": "wrong"}]
)
def test_reject_ineligible_checkpoints(options, tmp_path, changes):
    source = torch.load(options.mm, weights_only=True, map_location="cpu")
    source["config"].update(changes)
    options.mm = tmp_path / "invalid.pt"
    torch.save(source, options.mm)
    with pytest.raises(ValueError, match="checkpoint|configuration"):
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
    options.mm = options.models.parent / "qwen.pt"
    with pytest.raises(ValueError, match="Incompatible reader checkpoint"):
        export.run(options)
    assert not list(options.out.parent.iterdir())


def test_export_amp_guard_and_version(options):
    options.qwen = options.qwen[:1]
    options.amp = True
    options.version = "2.1.0"
    export.run(options)
    manifest = json.loads((options.out / "manifest.json").read_bytes())
    assert manifest["version"] == "2.1.0"
    assert manifest["shared_name_guard"]["rule"] == "guard-v3/shared-amp"
    with S2AFFV2.from_pretrained(options.out, preset="balanced", device="cpu") as model:
        assert model._bundle.shared_names_amp is True
