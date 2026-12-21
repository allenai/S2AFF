"""
Replay harness: run a fixed list of affiliation strings through S2AFF and diff two runs.

Use it to check that a change which should not alter outputs (a speedup, a refactor)
really leaves them identical, and to list every changed answer when a change is meant
to alter them.

    # record outputs of the current build
    python scripts/replay.py run --input strings.txt --out new.jsonl --batch-size 100

    # compare two recordings; exits 1 on any difference beyond the tolerance
    python scripts/replay.py diff old.jsonl new.jsonl --report diff.json

Inputs for `run`: .txt (one string per line), .csv (column `raw_affiliation` or
`original_affiliation`, or --column), .jsonl (field `raw_affiliation`), or a directory of
.jsonl files read in natural filename order (so an earlier recording split into
`outputs_r0.jsonl`, `outputs_r1.jsonl`, ... keeps its order). Files are concatenated and split
by --batch-size, so batches match the recording only when each file held one batch of that size
and no string repeats across files (repeats are dropped unless --keep-duplicates).

`diff` aligns records by raw_affiliation, so the two runs may differ in order and batching.
"""

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time

OUTPUT_FIELDS = (
    "raw_affiliation",
    "main_from_ner",
    "child_from_ner",
    "address_from_ner",
    "stage1_candidates",
    "stage1_scores",
    "stage2_candidates",
    "stage2_scores",
    "top_candidate_display_name",
    "ror_version",
)
CORE_FIELDS = ("stage2_candidates", "stage2_scores")
NER_FIELDS = ("main_from_ner", "child_from_ner", "address_from_ner")
CANDIDATE_FIELDS = (("stage1_candidates", "stage1_scores"), ("stage2_candidates", "stage2_scores"))
NO_MATCH_IDS = {"", "NO_ROR_FOUND", "NO_CANDIDATES_FOUND"}
DEFAULT_SCORE_ATOL = 1e-6

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _natural_key(name):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def _expand_paths(paths, suffix=".jsonl"):
    expanded = []
    for path in paths:
        if os.path.isdir(path):
            names = sorted((n for n in os.listdir(path) if n.endswith(suffix)), key=_natural_key)
            expanded.extend(os.path.join(path, n) for n in names)
        else:
            expanded.append(path)
    if not expanded:
        raise SystemExit(f"no input files found in {paths}")
    return expanded


def read_texts(paths, column=None):
    texts = []
    for path in _expand_paths(paths):
        if path.endswith(".jsonl"):
            with open(path, encoding="utf-8") as f:
                texts.extend(json.loads(line)["raw_affiliation"] for line in f if line.strip())
        elif path.endswith(".csv"):
            with open(path, encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                col = column or next(
                    (c for c in ("raw_affiliation", "original_affiliation") if c in reader.fieldnames), None
                )
                if col is None or col not in reader.fieldnames:
                    raise SystemExit(f"{path}: no column {column or 'raw_affiliation/original_affiliation'}")
                texts.extend(row[col] for row in reader)
        else:
            with open(path, encoding="utf-8") as f:
                texts.extend(line.rstrip("\r\n") for line in f if line.strip())
    return texts


def read_records(paths):
    records = []
    for path in _expand_paths(paths):
        with open(path, encoding="utf-8") as f:
            records.extend(json.loads(line) for line in f if line.strip())
    return records


def dedup(texts):
    seen = set()
    return [t for t in texts if not (t in seen or seen.add(t))]


def _git_state(repo_root):
    def git(*args):
        try:
            return subprocess.run(
                ["git", "-C", repo_root, *args], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    sha = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": sha, "dirty": bool(status) if status is not None else None}


def _sha256(path):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_jsonable(record):
    out = {}
    for key in OUTPUT_FIELDS:
        value = record.get(key)
        if key.endswith("_scores") and value is not None:
            value = [float(s) for s in value]
        out[key] = value
    return out


def cmd_run(args):
    if os.environ.get("PYTHONHASHSEED") != str(args.hash_seed):
        env = dict(os.environ, PYTHONHASHSEED=str(args.hash_seed))
        return subprocess.run([sys.executable, os.path.abspath(__file__), *args.argv], env=env).returncode
    texts = read_texts(args.input, column=args.column)
    n_read = len(texts)
    if not args.keep_duplicates:
        texts = dedup(texts)
    texts = texts[args.skip :]
    if args.limit is not None:
        texts = texts[: args.limit]
    if not texts:
        raise SystemExit("no input strings")

    import lightgbm  # noqa: F401  must load before torch on macOS, or lightgbm segfaults
    import platform
    from importlib import metadata

    import torch

    from s2aff import S2AFF
    from s2aff.consts import PATHS, PROJECT_ROOT_PATH, ROR_VERSION
    from s2aff.model import NERPredictor, PairwiseRORLightGBMReranker
    from s2aff.ror import RORIndex

    t0 = time.perf_counter()
    ror_index = RORIndex()
    pairwise_model = PairwiseRORLightGBMReranker(ror_index)
    ner_predictor = NERPredictor(use_cuda=args.use_cuda)
    model = S2AFF(ner_predictor, ror_index, pairwise_model, pipeline=args.pipeline)
    load_s = time.perf_counter() - t0
    file_hashes = {
        "ror_data_sha256": _sha256(ror_index.ror_data_path),
        "lightgbm_model_sha256": _sha256(PATHS["lightgbm_model"]),
    }

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.perf_counter()
    with open(args.out, "w", encoding="utf-8") as f:
        for start in range(0, len(texts), args.batch_size):
            for record in model.predict(texts[start : start + args.batch_size]):
                f.write(json.dumps(_to_jsonable(record), ensure_ascii=False) + "\n")
            print(f"{min(start + args.batch_size, len(texts))}/{len(texts)}", file=sys.stderr, flush=True)
    predict_s = time.perf_counter() - t0

    def version(pkg):
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None

    meta = {
        "s2aff_version": version("s2aff"),
        "s2aff_rust_version": version("s2aff_rust"),
        "git": _git_state(PROJECT_ROOT_PATH),
        "ror_version": ROR_VERSION,
        **file_hashes,
        "stage1_pipeline": model.stage1_pipeline,
        "stage2_pipeline": model.stage2_pipeline,
        "use_cuda": args.use_cuda,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "machine": platform.machine(),
        "batch_size": args.batch_size,
        "python_hash_seed": args.hash_seed,
        "inputs": [os.path.basename(p) for p in args.input],
        "n_read": n_read,
        "n_predicted": len(texts),
        "load_seconds": round(load_s, 2),
        "predict_seconds": round(predict_s, 2),
        "ms_per_affiliation": round(1000 * predict_s / len(texts), 2),
    }
    with open(args.out + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))
    return 0


def top(record):
    candidates = record.get("stage2_candidates") or []
    scores = record.get("stage2_scores") or []
    ror_id = candidates[0] if candidates else ""
    score = float(scores[0]) if scores else 0.0
    return ror_id, score


def _score_of(record, ror_id):
    candidates = record.get("stage2_candidates") or []
    scores = record.get("stage2_scores") or []
    for cand, score in zip(candidates, scores):
        if cand == ror_id:
            return float(score)
    return None


def is_match(ror_id):
    return ror_id not in NO_MATCH_IDS


def _scores_close(left, right, atol):
    if len(left) != len(right):
        return False, math.inf
    max_delta = 0.0
    for a, b in zip(left, right):
        max_delta = max(max_delta, _score_delta(a, b))
    return max_delta <= atol, max_delta


def _score_delta(a, b):
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return 0.0 if math.isnan(a) and math.isnan(b) else math.inf
    return abs(a - b)


def _as_list(value):
    return None if value is None else list(value)


def compare_records(left, right, atol=DEFAULT_SCORE_ATOL):
    """Return (list of difference kinds, top-score delta) for one string's two records.

    A NER list holding the same items in another order is reported as `<field>:order_only`:
    parse_ner_prediction iterates a set, so that order depends on the process's hash seed.
    Two candidates swapped at the top, tied within each run and with the same top score in
    both, are `top_id:tie_order`: ties are not sorted stably. It still fails, since the stored answer changes.
    """
    kinds = []
    left_id, left_score = top(left)
    right_id, right_score = top(right)
    if left_id != right_id:
        if is_match(left_id) and is_match(right_id):
            left_other = _score_of(left, right_id)
            right_other = _score_of(right, left_id)
            tied = (
                left_other is not None
                and right_other is not None
                and _score_delta(left_score, right_score) <= atol
                and _score_delta(left_score, left_other) <= atol
                and _score_delta(right_score, right_other) <= atol
            )
            kinds.append("top_id:tie_order" if tied else "top_id:different_org")
        elif is_match(left_id):
            kinds.append("top_id:match_to_no_match")
        elif is_match(right_id):
            kinds.append("top_id:no_match_to_match")
        else:
            kinds.append("top_id:no_match_kind")
    score_delta = _score_delta(left_score, right_score)
    if left_id == right_id and score_delta > atol:
        kinds.append("top_score")

    for cand_field, score_field in CANDIDATE_FIELDS:
        if cand_field not in left or cand_field not in right:
            continue
        if cand_field == "stage2_candidates" and left_id != right_id:
            continue
        if _as_list(left[cand_field]) != _as_list(right[cand_field]):
            kinds.append(f"{cand_field}")
        else:
            left_scores, right_scores = _as_list(left.get(score_field)), _as_list(right.get(score_field))
            if left_scores is None or right_scores is None:
                close = left_scores is right_scores
            else:
                close, _ = _scores_close(left_scores, right_scores, atol)
            if not close:
                kinds.append(f"{score_field}")

    field = "top_candidate_display_name"
    if left_id == right_id and field in left and field in right and left[field] != right[field]:
        kinds.append(field)
    # A recording from a build without ror_version holds None; that is not a difference.
    if left.get("ror_version") is not None and right.get("ror_version") is not None and left["ror_version"] != right["ror_version"]:
        kinds.append("ror_version")

    for field in NER_FIELDS:
        if field in left and field in right and left[field] != right[field]:
            l, r = left[field], right[field]
            same_items = isinstance(l, list) and isinstance(r, list) and sorted(l) == sorted(r)
            kinds.append(f"{field}:order_only" if same_items else field)
    return kinds, score_delta


def is_failing(kind, strict_ner_order=False):
    return strict_ner_order or not kind.endswith(":order_only")


def _index(records, atol=DEFAULT_SCORE_ATOL, strict_ner_order=False):
    by_text = {}
    conflicting = []
    for record in records:
        text = record["raw_affiliation"]
        if text in by_text:
            kinds, _ = compare_records(by_text[text], record, atol)
            if any(is_failing(k, strict_ner_order) for k in kinds):
                conflicting.append(text)
            continue
        by_text[text] = record
    return by_text, conflicting


def _quantile(sorted_values, q):
    if not sorted_values:
        return None
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


def diff_records(left_records, right_records, atol=DEFAULT_SCORE_ATOL, max_examples=20, strict_ner_order=False):
    left, left_conflicts = _index(left_records, atol, strict_ner_order)
    right, right_conflicts = _index(right_records, atol, strict_ner_order)
    common = [t for t in left if t in right]
    output_fields = [k for k in OUTPUT_FIELDS if k != "raw_affiliation"]
    compared = set()
    one_side_only = {}
    core_missing = {}
    core_not_lists = {}
    length_mismatches = {"left": 0, "right": 0}
    for text in common:
        for side, record in (("left", left[text]), ("right", right[text])):
            candidates, scores = (record.get(f) for f in CORE_FIELDS)
            if isinstance(candidates, list) and isinstance(scores, list) and len(candidates) != len(scores):
                length_mismatches[side] += 1
        for field in output_fields:
            in_left, in_right = field in left[text], field in right[text]
            if field in CORE_FIELDS and not (in_left and in_right):
                core_missing[field] = core_missing.get(field, 0) + 1
            elif field in CORE_FIELDS and not (
                isinstance(left[text][field], list) and isinstance(right[text][field], list)
            ):
                core_not_lists[field] = core_not_lists.get(field, 0) + 1
            if in_left and in_right:
                compared.add(field)
            elif in_left or in_right:
                counts = one_side_only.setdefault(field, {"left": 0, "right": 0})
                counts["left" if in_left else "right"] += 1
    compared_fields = sorted(compared)
    if not any(left[t].get("ror_version") is not None and right[t].get("ror_version") is not None for t in common):
        compared_fields = [f for f in compared_fields if f != "ror_version"]

    kind_counts = {}
    examples = {}
    deltas = []
    n_identical = 0
    n_failing = 0
    n_same_top = 0
    left_matches = right_matches = 0
    for text in common:
        kinds, delta = compare_records(left[text], right[text], atol)
        left_id, left_score = top(left[text])
        right_id, right_score = top(right[text])
        left_matches += is_match(left_id)
        right_matches += is_match(right_id)
        if left_id == right_id:
            n_same_top += 1
            deltas.append(delta)
        if not kinds:
            n_identical += 1
        if any(is_failing(k, strict_ner_order) for k in kinds):
            n_failing += 1
        for kind in kinds:
            kind_counts[kind] = kind_counts.get(kind, 0) + 1
            bucket = examples.setdefault(kind, [])
            if len(bucket) < max_examples:
                bucket.append(
                    {
                        "raw_affiliation": text,
                        "left": {"ror_id": left_id, "score": left_score, **{f: left[text].get(f) for f in NER_FIELDS}},
                        "right": {"ror_id": right_id, "score": right_score, **{f: right[text].get(f) for f in NER_FIELDS}},
                    }
                )

    deltas.sort()
    n = len(common)
    only_left = len(left) - n
    only_right = len(right) - n
    report = {
        "n_left": len(left),
        "n_right": len(right),
        "n_common": n,
        "only_in_left": only_left,
        "only_in_right": only_right,
        "duplicate_strings_with_conflicting_outputs": {"left": len(left_conflicts), "right": len(right_conflicts)},
        "score_atol": atol,
        "compared_fields": compared_fields,
        "fields_on_one_side_only": dict(sorted(one_side_only.items())),
        "core_fields_not_compared": dict(sorted(core_missing.items())),
        "core_fields_not_lists": dict(sorted(core_not_lists.items())),
        "stage2_candidate_score_length_mismatches": length_mismatches,
        "strict_ner_order": strict_ner_order,
        "identical": n_identical,
        "identical_rate": n_identical / n if n else None,
        "failing": n_failing,
        "same_top_id": n_same_top,
        "same_top_id_rate": n_same_top / n if n else None,
        "match_rate": {"left": left_matches / n if n else None, "right": right_matches / n if n else None},
        "top_score_abs_delta_same_id": {
            "max": deltas[-1] if deltas else None,
            "p99": _quantile(deltas, 0.99),
            "p50": _quantile(deltas, 0.50),
            "n_above_atol": sum(d > atol for d in deltas),
        },
        "differences": dict(sorted(kind_counts.items())),
        "examples": examples,
    }
    report["passed"] = (
        n > 0
        and n_failing == 0
        and not core_missing
        and not core_not_lists
        and not any(length_mismatches.values())
        and only_left == 0
        and only_right == 0
        and not left_conflicts
        and not right_conflicts
    )
    return report


def _format_summary(report):
    n = report["n_common"]
    lines = [
        f"strings: left {report['n_left']}, right {report['n_right']}, common {n}"
        f" (only left {report['only_in_left']}, only right {report['only_in_right']})",
        f"compared fields: {', '.join(report['compared_fields'])}",
    ]
    if report["fields_on_one_side_only"]:
        lines.append(
            "fields not compared, strings where only one side has them: "
            + ", ".join(
                f"{field} (left {c['left']}, right {c['right']})"
                for field, c in report["fields_on_one_side_only"].items()
            )
        )
    if report["core_fields_not_compared"]:
        lines.append(
            "core fields not compared, strings missing them on either side: "
            + ", ".join(f"{field} ({count})" for field, count in report["core_fields_not_compared"].items())
        )
    if report["core_fields_not_lists"]:
        lines.append(
            "core fields not lists, strings where either side holds another value: "
            + ", ".join(f"{field} ({count})" for field, count in report["core_fields_not_lists"].items())
        )
    mismatches = report["stage2_candidate_score_length_mismatches"]
    if mismatches["left"] or mismatches["right"]:
        lines.append(
            "strings with different numbers of stage2 candidates and scores:"
            f" left {mismatches['left']}, right {mismatches['right']}"
        )
    if n:
        lines += [
            f"identical (scores within {report['score_atol']:g}): {report['identical']}/{n}"
            f" = {100 * report['identical_rate']:.3f}%",
            f"failing differences: {report['failing']}"
            + ("" if report["strict_ner_order"] else " (NER order-only differences do not fail; --strict-ner-order)"),
            f"same top ROR id: {report['same_top_id']}/{n} = {100 * report['same_top_id_rate']:.3f}%",
            f"match rate: left {100 * report['match_rate']['left']:.2f}%, right {100 * report['match_rate']['right']:.2f}%",
        ]
        d = report["top_score_abs_delta_same_id"]
        if d["max"] is not None:
            lines.append(
                f"top-score |delta| when top id is the same: max {d['max']:.3g}, p99 {d['p99']:.3g},"
                f" p50 {d['p50']:.3g}, above tolerance {d['n_above_atol']}"
            )
    conflicts = report["duplicate_strings_with_conflicting_outputs"]
    if conflicts["left"] or conflicts["right"]:
        lines.append(f"duplicate strings with conflicting outputs: left {conflicts['left']}, right {conflicts['right']}")
    if report["differences"]:
        lines.append("differences (a string can have several):")
        lines += [f"  {kind}: {count}" for kind, count in report["differences"].items()]
    lines.append("PASS" if report["passed"] else "FAIL")
    return "\n".join(lines)


def cmd_diff(args):
    report = diff_records(
        read_records([args.left]),
        read_records([args.right]),
        atol=args.score_atol,
        max_examples=args.max_examples,
        strict_ner_order=args.strict_ner_order,
    )
    print(_format_summary(report))
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1, ensure_ascii=False)
    return 0 if report["passed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run input strings through S2AFF and record the outputs")
    run.add_argument("--input", nargs="+", required=True, help="input files or directories of .jsonl files")
    run.add_argument("--out", required=True, help="output .jsonl; run metadata goes to <out>.meta.json")
    run.add_argument("--column", default=None, help="CSV column holding the strings")
    run.add_argument("--batch-size", type=int, default=100, help="strings per S2AFF.predict call")
    run.add_argument("--skip", type=int, default=0, help="drop the first N strings (after dedup)")
    run.add_argument("--limit", type=int, default=None, help="keep at most N strings (after skip)")
    run.add_argument("--keep-duplicates", action="store_true", help="do not drop repeated strings")
    run.add_argument("--use-cuda", action="store_true", help="run NER on the GPU")
    run.add_argument(
        "--hash-seed", type=int, default=0, help="PYTHONHASHSEED for the run; NER list order depends on it"
    )
    run.add_argument("--pipeline", choices=["python", "rust"], default=None, help="default: S2AFF's own choice")

    diff = sub.add_parser("diff", help="compare two recordings")
    diff.add_argument("left", help="baseline .jsonl file or directory")
    diff.add_argument("right", help="candidate .jsonl file or directory")
    diff.add_argument("--score-atol", type=float, default=DEFAULT_SCORE_ATOL, help="absolute score tolerance")
    diff.add_argument("--report", default=None, help="write the full JSON report here")
    diff.add_argument(
        "--strict-ner-order", action="store_true", help="also fail on NER lists that differ only in order"
    )
    diff.add_argument("--max-examples", type=int, default=20, help="examples kept per difference kind")

    args = parser.parse_args(argv)
    args.argv = sys.argv[1:] if argv is None else list(argv)
    if args.command == "run":
        return cmd_run(args)
    return cmd_diff(args)


if __name__ == "__main__":
    sys.exit(main())
