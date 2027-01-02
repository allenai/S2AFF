"""Registry updates from a published serving directory need only a new ROR dump."""

from __future__ import annotations

import json
import shutil

import pytest
import torch
import update_ror
from s2aff import S2AFFV2
from s2aff.v2 import _bundle, refresh
from s2aff.v2.io import digest
from v2_fixtures import VERSION

NEW = "v2.18-2027-01-01"


@pytest.mark.parametrize("fast_only,link", [(False, False), (True, True)])
def test_refresh_uses_only_original_bundle_and_dump(bundle, tmp_path, capsys, fast_only, link):
    ignore = shutil.ignore_patterns("qwen*.pt", "Qwen3-4B-Base") if fast_only else None
    source = shutil.copytree(bundle, tmp_path / "source", ignore=ignore)
    manifest = json.loads((source / "manifest.json").read_bytes())
    manifest["verification"] = {"sample_sha256": "old-dev-sample"}
    (source / "manifest.json").write_text(json.dumps(manifest))
    original = {p: digest(p) for p in source.rglob("*") if p.is_file()}
    pin = original[source / "manifest.json"]
    rows = json.loads((bundle.parent / f"{VERSION}-ror-data.json").read_bytes())
    rows[9]["id"] = "https://ror.org/000000099"
    rows[1]["names"] = rows[1]["names"][:1]
    dump = tmp_path / f"{NEW}-ror-data.json"
    dump.write_text(json.dumps(rows))
    out = tmp_path / "new"
    args = ["--dump", str(dump), "--bundle", str(source), "--manifest-sha256", pin, "--out", str(out)]
    if link:
        args.append("--link-weights")
    refresh.main(args)
    report = json.loads(capsys.readouterr().out)
    new_pin = digest(out / "manifest.json")
    assert report == {"ror_version": NEW, "indexed": len(rows), "manifest_sha256": new_pin}
    assert new_pin != pin
    assert "verification" not in json.loads((out / "manifest.json").read_bytes())
    assert (out / "mmbert.pt").samefile(source / "mmbert.pt") == link
    assert not (out / "manifest.json").samefile(source / "manifest.json")
    for preset in ["fast"] if fast_only else ["fast", "balanced", "accurate"]:
        with S2AFFV2.from_pretrained(out, preset, device="cpu", manifest_sha256=new_pin, ror_version=NEW) as model:
            assert model.predict("grid.1234.a").ror_ids == [rows[9]["id"]]
            assert model.predict("SCU").ror_ids
    with S2AFFV2.from_pretrained(source, "fast", device="cpu", manifest_sha256=pin, ror_version=VERSION) as previous:
        assert not previous.predict("SCU").ror_ids
        assert previous.predict("grid.1234.a").ror_ids == ["https://ror.org/000000009"]
    assert {p: digest(p) for p in source.rglob("*") if p.is_file()} == original
    with pytest.raises(FileExistsError):
        refresh.main(args)


def test_refresh_rejects_bad_pin_and_nested_output(bundle, tmp_path):
    out = tmp_path / "out"
    args = ["--bundle", str(bundle), "--dump", str(bundle.parent / f"{VERSION}-ror-data.json")]
    with pytest.raises(ValueError, match="Manifest SHA-256"):
        refresh.main([*args, "--out", str(out), "--manifest-sha256", "0" * 64])
    with pytest.raises(ValueError, match="outside"):
        refresh.main([*args, "--out", str(bundle / "child")])
    assert not out.exists() and not (bundle / "child").exists()


def test_only_original_release_can_omit_registry_pins(bundle, tmp_path, monkeypatch, caplog):
    """Mirror the published manifest shape, its one ambiguous GRID ID and the two source supplements."""
    source = shutil.copytree(bundle, tmp_path / "old", ignore=shutil.ignore_patterns("qwen*.pt", "Qwen3-4B-Base"))
    index = source / "registry/index.pt"
    state = torch.load(index, weights_only=True)
    state["grid"]["grid.6546.1"] = state["ids"][0]
    torch.save(state, index)
    nested = source / "registry/manifest.json"
    old = json.loads(nested.read_bytes())
    del old["shared_name_guard"]
    for name in (*_bundle.SNAPSHOT_FILES, "shared_names.json"):
        old["files"].pop(name, None)
    old["files"]["index.pt"] = digest(index)
    old["wikidata_sha256"] = "f" * 64
    nested.write_text(json.dumps(old))
    path = source / "manifest.json"
    original = json.loads(path.read_bytes())
    original["files"]["registry/index.pt"] = digest(index)
    original["files"]["registry/manifest.json"] = digest(nested)
    original["shared_name_guard"]["company_main_sha256"] = "e" * 64
    path.write_text(json.dumps(original))
    pin = digest(path)
    with pytest.raises(ValueError, match="snapshot differs"):
        S2AFFV2.from_pretrained(source, "fast", device="cpu", manifest_sha256=pin)
    monkeypatch.setattr(_bundle, "PUBLISHED_MANIFEST", pin)
    with S2AFFV2.from_pretrained(source, "fast", device="cpu", manifest_sha256=pin) as ordinary:
        assert ordinary.predict("grid.6546.1").ror_ids == [state["ids"][0]]
    monkeypatch.setattr(_bundle, "PUBLISHED_INDEX", digest(index))
    with S2AFFV2.from_pretrained(source, "fast", device="cpu", manifest_sha256=pin) as published:
        assert not published.predict("grid.6546.1").ror_ids
        assert published.predict("grid.1234.a").ror_ids == [state["ids"][9]]
    out = tmp_path / "new"
    dump = bundle.parent / f"{VERSION}-ror-data.json"
    refresh.main(["--bundle", str(source), "--dump", str(dump), "--out", str(out), "--manifest-sha256", pin])
    assert "--wikidata is omitted" in caplog.text and "f" * 64 in caplog.text
    assert "--company-main is omitted" in caplog.text and "e" * 64 in caplog.text
    with S2AFFV2.from_pretrained(out, "fast", device="cpu", manifest_sha256=digest(out / "manifest.json")) as new:
        assert new.predict("grid.1234.a").ror_ids == [state["ids"][9]]
    caplog.clear()
    refresh.main(["--bundle", str(out), "--dump", str(dump), "--out", str(tmp_path / "again")])
    assert "--wikidata" not in caplog.text and "--company-main" not in caplog.text


def test_refresh_cannot_silently_drop_full_bundle_weights(bundle, tmp_path, monkeypatch):
    source = shutil.copytree(bundle, tmp_path / "source")
    out = tmp_path / "new"
    build = refresh.rebuild_v2

    def remove_qwen_after_verification(*args, **kwargs):
        for weight in source.glob("qwen*.pt"):
            weight.unlink()
        return build(*args, **kwargs)

    monkeypatch.setattr(refresh, "rebuild_v2", remove_qwen_after_verification)
    dump = bundle.parent / f"{VERSION}-ror-data.json"
    with pytest.raises(FileNotFoundError):
        refresh.main(["--bundle", str(source), "--dump", str(dump), "--out", str(out)])
    assert not out.exists()


@pytest.mark.parametrize("name", ["ror.json", "v2.1-2027-02-30-ror-data.json", "v1.12-2027-01-01-ror-data.json"])
def test_bad_dump_name_fails_before_any_model_or_upload(tmp_path, monkeypatch, name):
    monkeypatch.setattr(update_ror, "_publish_latest", lambda: pytest.fail("unexpected remote access"))
    with pytest.raises(ValueError):
        update_ror.main(
            ["v2", "--dump", name, "--base", "missing", "--checkpoint", "missing", "--out", str(tmp_path / "out")]
        )
    assert not list(tmp_path.iterdir())


def test_noop_flag_removed(tmp_path):
    with pytest.raises(SystemExit):
        refresh.main(["--bundle", "source", "--dump", "dump", "--out", str(tmp_path / "out"), "--amp"])
