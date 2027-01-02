"""Build a local ROR index or refresh an immutable serving bundle with its existing weights."""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from . import _bundle, shared_names
from .io import Row, digest

_LOG = logging.getLogger(__name__)


def _version(dump: Path) -> str:
    match = re.fullmatch(r"(v2\.[0-9]+-([0-9]{4}-[0-9]{2}-[0-9]{2}))-ror-data\.json", dump.name)
    if match is None:
        raise ValueError("Expected a versioned ROR dump named v2.<minor>-YYYY-MM-DD-ror-data.json")
    date.fromisoformat(match[2])
    return match[1]


def rebuild_v2(
    dump: Path,
    base: Path,
    checkpoint: Path,
    out: Path,
    *,
    wikidata: Path | None = None,
    company_main: Path | None = None,
    device: str = "cpu",
) -> Row:
    """Build a standalone registry from a frozen local SPECTER3 snapshot."""
    from .retriever import Index, Retriever
    from .ror_rich import build_release

    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Use a new directory for the rebuilt index: {out}")
    version = _version(dump)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as work:
        release = Path(work) / "release"
        dump_sha = digest(dump)
        checkpoint_sha = digest(checkpoint)
        counts = build_release(dump, release, wikidata)
        guard = shared_names.build_from_dump(release, dump, dump_sha, company_main)
        # Use the captured files for embedding. The ordinary release inventory
        # then binds the exact tokenizer, special tokens and encoder configuration.
        _bundle.copy_snapshot(base, release)
        model, tok = Retriever.load(release, checkpoint)
        index = Index.build(model.to(device), tok, release / "passages.jsonl")
        if digest(checkpoint) != checkpoint_sha:
            raise ValueError("Retriever checkpoint changed during registry build")
        index.save(release / "index.pt", checkpoint, release / "ror_rich.jsonl")
        manifest = {
            "ror_version": version,
            "dump_sha256": dump_sha,
            "wikidata_sha256": digest(wikidata) if wikidata else None,
            "checkpoint_sha256": checkpoint_sha,
            "shared_name_guard": guard,
            "files": {p.name: digest(p) for p in sorted(release.iterdir())},
            **counts,
        }
        (release / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
        release.rename(out)
        return manifest


def refresh_bundle(args: argparse.Namespace) -> Row:
    """Reuse verified serving weights without training inputs or a new adapter export."""
    source = args.bundle.resolve(strict=True)
    out = args.out.resolve()
    if args.out.is_symlink() or out.exists():
        raise FileExistsError(f"Use a new bundle directory: {args.out}")
    if out.is_relative_to(source):
        raise ValueError("Output must be outside the immutable source bundle")
    _version(args.dump)
    bundle = _bundle.verify(source, "fast", manifest_sha256=args.manifest_sha256, ror_version=None)
    previous = _bundle.read_json(source / "registry/manifest.json")
    for flag, supplied, expected, effect in (
        ("--wikidata", args.wikidata, previous.get("wikidata_sha256"), "retrieval passages and reader aliases"),
        (
            "--company-main",
            args.company_main,
            bundle.manifest["shared_name_guard"].get("company_main_sha256"),
            "shared-name abstention",
        ),
    ):
        if expected and (supplied is None or digest(supplied) != expected):
            _LOG.warning(
                "%s is %s. The source used SHA-256 %s. This may change %s.",
                flag,
                "omitted" if supplied is None else "different from the source",
                expected,
                effect,
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        registry = Path(tmp) / "release"
        release = rebuild_v2(
            args.dump,
            source / _bundle.RETRIEVER_BASE,
            source / "retriever.pt",
            registry,
            wikidata=args.wikidata,
            company_main=args.company_main,
            device=args.device,
        )
        root = Path(tmp) / "bundle"
        root.mkdir()
        # A Fast-only source retains the original pins for omitted Qwen files.
        manifest = bundle.manifest.copy()
        files = manifest["files"].copy()
        for name in bundle.files:
            if name.startswith("registry/") or name == shared_names.FILE:
                continue
            src = source / name
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if args.link_weights and src.suffix == ".pt":
                target.hardlink_to(src)
            else:
                shutil.copyfile(src, target)
        _bundle.stage_registry(registry, root)
        for name in [shared_names.FILE, *(f"registry/{name}" for name in _bundle.REGISTRY_FILES)]:
            files[name] = digest(root / name)
        # The source's parity sample used its old registry and cannot certify new candidates.
        manifest.pop("verification", None)
        manifest.update(files=files, ror_version=release["ror_version"], shared_name_guard=release["shared_name_guard"])
        path = root / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf8")
        pin = digest(path)
        _bundle.verify(root, "fast", manifest_sha256=pin, ror_version=release["ror_version"])
        root.rename(out)
        return {"manifest_sha256": pin, "ror_version": release["ror_version"], "indexed": release["indexed"]}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle", type=Path, help="Existing serving bundle to refresh")
    source.add_argument("--base", type=Path, help="Local SPECTER3 snapshot for a standalone index")
    parser.add_argument("--manifest-sha256", help="Trusted SHA-256 of the input bundle manifest")
    parser.add_argument(
        "--link-weights", action="store_true", help="Hard-link immutable checkpoints on the same volume"
    )
    parser.add_argument("--checkpoint", type=Path, help="Full SPECTER3 checkpoint for --base")
    parser.add_argument("--wikidata", type=Path, help="Optional Wikidata alias JSONL")
    parser.add_argument("--company-main", type=Path, help="Optional company overrides TSV")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args(argv)
    if args.bundle is not None:
        if args.checkpoint is not None:
            parser.error("--bundle already contains the retriever checkpoint")
        result = refresh_bundle(args)
    else:
        if args.checkpoint is None or args.manifest_sha256 is not None or args.link_weights:
            parser.error("--base requires --checkpoint. Manifest pins and weight linking apply only to --bundle.")
        result = rebuild_v2(
            args.dump,
            args.base,
            args.checkpoint,
            args.out,
            wikidata=args.wikidata,
            company_main=args.company_main,
            device=args.device,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
