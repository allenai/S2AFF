"""Fixed-threshold reader and retrieval evaluation on the unsealed Gate 1 suites."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from . import TAU
from .cascade import PRESETS, Prediction, average, offline
from .io import Row, candidates, check_input, digest, rows, unique
from .provenance import COUNTS, SUITES

DRAWS = 2000
KS = (8, 12, 24)
# This is a post-score validation extension. Keep the original provenance counts
# for replaying training exclusions, which already cover all 29,000 S2 inputs.
MOVED_COUNT = 84
MOVED_SHA256 = "32034267152d47c919be25126556f03bbee0abe7c5cf45d268bc36354dffb1b7"
# Use the audit's source order for reproducible stratified bootstrap draws.
OLD_SOURCES = {
    "bench:s2aff_gold": 613,
    "bench:openalex_test_v2": 17296,
    "bench:crossref_2024": 2829,
    "bench:springer_nature_2023": 2922,
    "bench:cwts": 864,
    "bench:ror_api_logs_2023": 632,
    "bench:crossref_publisher_2023": 6331,
    "bench:affrodb": 1349,
    "final:openalex_test_v1": 17191,
    "final:setpoint_affiliations": 1794,
    "final:setpoint_datacite": 2795,
}
FULL_SLICES = {"gold": COUNTS["s2_gap_dev"], "knowledge": 106, "context_empty": 22}
Vector = NDArray[np.float64]
Mask = NDArray[np.intp]
Groups = list[Mask]
Scores = dict[str, Vector]


@dataclass
class Suite:
    """Rows and nonempty strata. A macro slice weights each source equally."""

    gold: list[Row]
    slices: dict[str, Groups]


def _extend_validation(root: Path, gold: list[Row]) -> None:
    """Append the adjudicated empty answers without importing any evaluated rankings."""
    path = root / "gold/test29k/shared_rule/labels_shared_rule_moved.jsonl"
    if digest(path) != MOVED_SHA256:
        raise ValueError("Shared-name validation SHA-256 mismatch")
    moved = unique(rows(path), "row_id")
    if len(moved) != MOVED_COUNT:
        raise ValueError("Incomplete shared-name validation")
    for rid, row in moved.items():
        if row["required"] != [] or row["optional"] != [] or row["former"] != [] or not row["abstain"]:
            raise ValueError("Expected only abstentions in shared-name validation")
        gold.append({"id": rid, "string": row["string"], "required": [], "optional": [], "former": [], "promoted": []})
    unique(gold)


def inputs(root: Path, name: str) -> list[Row]:
    """Read a named unsealed suite, with strict row and ID coverage."""
    if name not in COUNTS:
        raise ValueError("Unknown evaluation suite")
    path = root / ("prod/s2_gap/gold/dev_gold.jsonl" if name == "s2_gap_dev" else f"v2/data/{name}.jsonl")
    gold = list(rows(path))
    if len(unique(gold)) != COUNTS[name]:
        raise ValueError(f"Incomplete {name} gold")
    if name == "validation":
        _extend_validation(root, gold)
    return gold


def _full_gold(root: Path, path: Path) -> list[Row]:
    """Accept only the development extension of the same adjudicated S2 rows."""
    gold = list(rows(path))
    if len(unique(gold)) != sum(FULL_SLICES.values()):
        raise ValueError("Incomplete s2_gap_full gold")
    dev = unique(inputs(root, "s2_gap_dev"))
    for row in gold:
        if row.get("_slice") not in FULL_SLICES:
            raise ValueError("Unknown s2_gap_full slice")
        original = dev.get(row["id"])
        if (original is not None) != (row["_slice"] == "gold") or (
            original is not None
            and (
                row["string"] != original["string"]
                or any(set(row[key]) != set(original[key]) for key in ("required", "optional"))
            )
        ):
            raise ValueError("s2_gap_full gold differs from s2_gap_dev")
    return gold


def suite(root: Path, name: str, *, full: Path | None = None) -> Suite:
    """Build published slices from adjudications and source metadata, independent of predictions."""
    if name == "s2_gap_full" and full is not None:
        gold = _full_gold(root, full)
    elif name in SUITES:
        gold = inputs(root, name)
    else:
        raise ValueError("Unknown scoring suite or missing development extension")
    slices = {"all": [np.arange(len(gold), dtype=np.intp)]}

    def add(label: str, include: Iterable[bool], expected: int) -> None:
        mask = np.flatnonzero(list(include))
        if mask.size != expected:
            raise ValueError(f"Unexpected {name} {label} count: {mask.size}")
        slices[label] = [mask]

    if name == "old_test":
        sources: dict[str, list[int]] = defaultdict(list)
        for i, row in enumerate(gold):
            sources[row["id"].split("|", 1)[0]].append(i)
        if {source: len(indices) for source, indices in sources.items()} != OLD_SOURCES:
            raise ValueError("Unexpected old_test source coverage")
        slices["macro"] = [np.asarray(sources[source], dtype=np.intp) for source in OLD_SOURCES]
        for source, indices in zip(OLD_SOURCES, slices["macro"], strict=True):
            slices["src:" + source.split(":", 1)[1]] = [indices]
        nl = {
            "final:setpoint_affiliations|affiliations-" + r["id"]
            for r in rows(root / "sources/setpoint/affiliations/test.jsonl")
            if r["source"] == "openalex_non_latin"
        }
        add("setpoint_nl", (r["id"] in nl for r in gold), 673)
        add("former", (bool(r["former"]) for r in gold), 117)
    elif name == "s2_gap_dev":
        ids = {row["id"] for row in gold}
        meta = unique(row for row in rows(root / "prod/s2_gap/train/metadata.jsonl") if row["id"] in ids)
        if meta.keys() != ids:
            raise ValueError("Incomplete s2_gap_dev metadata")
        ordered = [meta[r["id"]] for r in gold]
        pdf = np.array([r["origin"] == "grobid.author_affiliation" for r in ordered])
        non_latin = np.array([bool(r.get("script")) for r in ordered])
        add("pdf", pdf, 1066)
        add("metadata", (r["origin"] == "paper_authors.resolved_affiliations" for r in ordered), 751)
        add("non_latin", non_latin, 616)
        add("pdf_non_latin", pdf & non_latin, 304)
        add("long_pdf", pdf & np.array([len(r["string"]) > 200 for r in gold]), 62)
        add("multiline_pdf", (r.get("bucket") == "pdf_lines" for r in ordered), 189)
    elif name == "s2_gap_full":
        for label, size in FULL_SLICES.items():
            add(label, (r["_slice"] == label for r in gold), size)
    else:
        dropped = {
            r["row_id"]
            for path in (root / "gold/adjud1").glob("decisions_prod*.jsonl")
            for r in rows(path)
            if r["decision"] == "drop"
        }
        add("kept", (r["id"] not in dropped for r in gold), 3235 if name == "t2_dev" else 2958)
    return Suite(gold, slices)


def aligned(gold: Sequence[Row], path: Path) -> list[Row]:
    """Align by ID. A duplicate, missing, or extra prediction invalidates the run."""
    by_id = unique(rows(path))
    if by_id.keys() != unique(gold).keys():
        raise ValueError(f"Prediction coverage mismatch in {path}")
    return [by_id[r["id"]] for r in gold]


def prediction(row: Row) -> Prediction:
    """Validate saved candidate probabilities and any redundant answer."""
    pred = Prediction(candidates(row), row["probabilities"], row.get("routed", False))
    if "ror_ids" in row and set(row["ror_ids"]) != set(pred.answer):
        raise ValueError("Stored answer disagrees with probabilities at tau=0.50")
    return pred


def answer(row: Row) -> list[str]:
    """Accept probability output or a baseline's explicit answer set."""
    if "probabilities" in row:
        return prediction(row).answer
    ids = row.get("ror_ids")
    if not isinstance(ids, list) or any(not isinstance(c, str) or not c for c in ids) or len(ids) != len(set(ids)):
        raise ValueError("Expected distinct ROR IDs")
    return ids


def _link_counts(gold: Row, chosen: Iterable[str], successors: Mapping[str, str]) -> tuple[int, int, int]:
    """Count each resolved (row, ROR) once. Optional-only answers are neutral."""
    selected = {successors.get(c, c) for c in chosen}
    need = {successors.get(c, c) for c in gold["required"]}
    optional = {successors.get(c, c) for c in gold["optional"]}
    return len(selected & need), len(selected - need - optional), len(need - selected)


def exact(gold: Row, chosen: Iterable[str]) -> bool:
    """An exact set includes all required IDs and no disallowed IDs."""
    _, fp, fn = _link_counts(gold, chosen, {})
    return fp == fn == 0


def accuracy(
    gold: Sequence[Row], answers: Iterable[Iterable[str]], successors: Mapping[str, str] | None = None
) -> Scores:
    """Keep per-row exact points and TP/FP/FN counts for paired link resampling."""
    mapping = successors or {}
    counts = np.empty((len(gold), 3), dtype=np.float64)
    for i, (row, ids) in enumerate(zip(gold, answers, strict=True)):
        counts[i] = _link_counts(row, ids, mapping)
    return {"exact": (counts[:, 1:] == 0).all(axis=1) * 100.0, "links": counts}


def retrieval(gold: Sequence[Row], ranked: Sequence[Row], successors: Mapping[str, str]) -> Scores:
    """Completeness includes empty rows. Both MRR variants use nonempty rows only."""

    def norm(ids: list[str]) -> list[str]:
        return list(dict.fromkeys(successors.get(c, c) for c in ids))

    scores = {f"complete@{k}": np.empty(len(gold)) for k in KS}
    first = np.full(len(gold), np.nan)
    deep = np.full(len(gold), np.nan)
    for i, (r, item) in enumerate(zip(gold, ranked, strict=True)):
        ids = norm(candidates(item, 24))
        if len(ids) < 24:
            raise ValueError("Fewer than 24 candidates after successor resolution")
        pos = {c: j for j, c in enumerate(ids[:24], 1)}
        ranks = [pos.get(c, 25) for c in norm(r["required"])]
        last = max(ranks, default=0)
        for k in KS:
            scores[f"complete@{k}"][i] = 100.0 if last <= k else 0.0
        if ranks:
            first[i] = 1 / min(ranks) if min(ranks) <= 24 else 0.0
            deep[i] = 1 / last if last <= 24 else 0.0
    scores.update(mrr_first_at_24=first, mrr_deep_at_24=deep)
    return scores


def mean(values: Vector, groups: Groups, *, exact_match: bool = False) -> float:
    """Average source means for macro, or a single group for micro."""
    if exact_match:
        # Gate 1 converts each source's match rate to percent after averaging.
        # Paired deltas instead average the per-row differences in points.
        return float(np.mean([(values[g] / 100).mean() * 100 for g in groups]))
    return float(np.mean([values[g].mean() for g in groups]))


def paired(left: Vector, right: Vector, groups: Groups) -> Row:
    """Paired percentile interval, stratified for macro.

    Multinomial counts of the observed differences are exactly equivalent to
    sampling row indices with replacement. This bounds memory even for old_test.
    """
    if not np.array_equal(np.isfinite(left), np.isfinite(right)):
        raise ValueError("Paired populations differ")
    diff = left - right
    rng = np.random.default_rng(0)
    draws = np.zeros(DRAWS)
    won = lost = 0
    for g in groups:
        d = diff[g]
        values, counts = np.unique(d, return_counts=True)
        if not len(g) or not np.isfinite(values).all():
            raise ValueError("Invalid resampling stratum")
        won += int(np.sum(d > 0))
        lost += int(np.sum(d < 0))
        draws += (rng.multinomial(len(g), counts / len(g), size=DRAWS) @ values) / len(g)
    return {
        "delta": mean(diff, groups),
        "ci95": np.percentile(draws / len(groups), [2.5, 97.5]).tolist(),
        "wins": won,
        "losses": lost,
    }


def _f1(totals: Vector) -> Vector:
    """Link F1 in percentage points. No required or erroneous links scores 100."""
    twice_tp = 2 * totals[..., 0]
    denominator = twice_tp + totals[..., 1] + totals[..., 2]
    return 100 * np.divide(twice_tp, denominator, out=np.ones_like(denominator), where=denominator > 0)


def _link_draws(counts: Mapping[str, Vector], groups: Groups) -> dict[str, Vector]:
    """Resample whole rows jointly across systems and recompute F1 in each stratum."""
    rng = np.random.default_rng(0)
    draws = np.zeros((DRAWS, len(counts)))
    for group in groups:
        n = len(group)
        # One shared count matrix per stratum. Bound the row weights even on old_test.
        matrix = np.column_stack([values[group] for values in counts.values()])
        probabilities = np.full(n, 1 / n)
        chunk = min(200, max(1, 1_000_000 // n))
        for start in range(0, DRAWS, chunk):
            size = min(chunk, DRAWS - start)
            weights = rng.multinomial(n, probabilities, size=size).astype(np.float64)
            totals = (weights @ matrix).reshape(size, len(counts), 3)
            draws[start : start + size] += _f1(totals) / len(groups)
    return {name: draws[:, i] for i, name in enumerate(counts)}


def _link_summary(
    systems: Mapping[str, Scores], groups: Groups, pairs: Sequence[tuple[str, str]], seeds: Mapping[str, list[str]]
) -> Row:
    counts = {name: scores["links"] for name, scores in systems.items()}
    points = {
        name: float(_f1(np.stack([values[g].sum(axis=0) for g in groups])).mean()) for name, values in counts.items()
    }
    # Average seed-level F1s, not pooled links or thresholded average probabilities.
    for name, members in seeds.items():
        points[name] = float(np.mean([points[m] for m in members]))
    cell: Row = {"n": sum(len(g) for g in groups), "systems": points, "pairs": {}}
    if seeds:
        cell["sd"] = {name: float(np.std([points[m] for m in members], ddof=1)) for name, members in seeds.items()}
    if pairs:
        compared = {name for pair in pairs for name in pair}
        needed = {m for name in compared for m in seeds.get(name, [name])}
        draws = _link_draws({name: c for name, c in counts.items() if name in needed}, groups)
        for name in seeds.keys() & compared:
            draws[name] = np.mean([draws[m] for m in seeds[name]], axis=0)
        for a, b in pairs:
            cell["pairs"][f"{a}-{b}"] = {
                "delta": points[a] - points[b],
                "ci95": np.percentile(draws[a] - draws[b], [2.5, 97.5]).tolist(),
            }
    return cell


def summarize(
    data: Suite, systems: Mapping[str, Scores], pairs: Sequence[tuple[str, str]], seeds: Mapping[str, list[str]]
) -> Row:
    """Summarize all slices, paired deltas, and across-seed sample standard deviations."""
    scores = dict(systems)
    for name, members in seeds.items():
        if name in scores or len(members) != 3 or len(set(members)) != 3:
            raise ValueError("Expected a distinct group of three seeds")
        scores[name] = {"exact": np.mean([systems[m]["exact"] for m in members], axis=0)}
    report: Row = {}
    for label, groups in data.slices.items():
        cell: Row = {}
        for metric, values in next(iter(scores.values())).items():
            if metric == "links":
                cell["link_f1"] = _link_summary(systems, groups, pairs, seeds)
                continue
            strata = [g[np.isfinite(values[g])] for g in groups]
            if metric.startswith("mrr_") and not any(len(g) for g in strata):
                # For example, context_empty has no required IDs to rank.
                cell[metric] = {"n": 0, "systems": dict.fromkeys(scores), "pairs": {}}
                continue
            if any(not len(g) for g in strata):
                raise ValueError("Empty metric population")
            table = {name: mean(s[metric], strata, exact_match=metric == "exact") for name, s in scores.items()}
            diffs = {f"{a}-{b}": paired(scores[a][metric], scores[b][metric], strata) for a, b in pairs}
            cell[metric] = {"n": sum(len(g) for g in strata), "systems": table, "pairs": diffs}
            if seeds:
                cell[metric]["sd"] = {
                    name: float(np.std([table[m] for m in members], ddof=1)) for name, members in seeds.items()
                }
        report[label] = cell
    return report


def gate_b(old: Row, pdf: Row) -> Row:
    """Apply the Gate B limits to paired K=8 counts without rounding percentage points."""
    old_change = old["wins"] - old["losses"]
    pdf_change = pdf["wins"] - pdf["losses"]
    old_ok = old_change * 2000 >= -COUNTS["old_test"]
    return {
        "old_test_k8_ok": old_ok,
        "old_test_net": old_change,
        "pdf_k8_net": pdf_change,
        "pdf_k8_improved": pdf_change > 0,
        "pass": old_ok and pdf_change > 0,
    }


def readers(
    gold: list[Row],
    files: Mapping[str, Path],
    ensembles: Mapping[str, list[str]],
    pareto: Sequence[str] | None,
    *,
    successors: Mapping[str, str] | None = None,
    routed_blend_weight: float = 0.0,
    routing_sharpen: float = 1.0,
    second_reader_band: tuple[float, float] | None = None,
) -> dict[str, Scores]:
    """Score individual readers, aligned two-seed ensembles and the four fixed presets."""
    scores: dict[str, Scores] = {}
    needed = {s for group in ensembles.values() for s in group} | set(pareto or ())
    vectors = {}
    for name, path in files.items():
        raw = aligned(gold, path)
        if name in needed:
            vectors[name] = [prediction(r) for r in raw]
            scores[name] = accuracy(gold, (p.answer for p in vectors[name]), successors)
        else:
            scores[name] = accuracy(gold, (answer(r) for r in raw), successors)
    for name, members in ensembles.items():
        if name in scores or len(members) != 2 or len(set(members)) != 2:
            raise ValueError("Expected a distinct pair of seeds")
        a, b = members
        scores[name] = accuracy(
            gold, (average([p, q]).answer for p, q in zip(vectors[a], vectors[b], strict=True)), successors
        )
    if pareto:
        if len(set(pareto)) != 3 or set(PRESETS) & scores.keys():
            raise ValueError("Presets need distinct reader inputs and unused output names")
        fast, one, two = (vectors[k] for k in pareto)
        for preset in PRESETS:
            scores[preset] = accuracy(
                gold,
                (
                    offline(
                        preset,
                        f,
                        [q, r],
                        routed_blend_weight=routed_blend_weight,
                        routing_sharpen=routing_sharpen,
                        second_reader_band=second_reader_band,
                    ).answer
                    for f, q, r in zip(fast, one, two, strict=True)
                ),
                successors,
            )
    return scores


def named(specs: list[str]) -> dict[str, str]:
    """Parse unique name=value pairs without silently overwriting runs."""
    items = [s.partition("=") for s in specs]
    result = {name: value for name, _, value in items if name and value}
    if len(result) != len(specs):
        raise ValueError("Expected unique NAME=VALUE arguments")
    return result


def evaluate(args: argparse.Namespace) -> Row:
    """Evaluate each suite independently and record hashes of the scored files."""
    paths = {name: Path(folder) for name, folder in named(args.system).items()}
    if len({p.resolve() for p in paths.values()}) != len(paths):
        raise ValueError("Duplicate system directory")
    pairs = [(a, b) for a, b in args.pair]
    if args.gate_b:
        if not args.retrieval:
            raise ValueError("Gate B requires retrieval lists")
        a, b = args.gate_b
        if (a, b) not in pairs:
            pairs.append((a, b))
    seeds = {k: v.split(",") for k, v in named(args.seeds).items()}
    ensembles = {k: v.split(",") for k, v in named(args.ensemble).items()}
    if args.retrieval and (seeds or ensembles or args.pareto):
        raise ValueError("Reader combinations cannot be used with retrieval")
    full = getattr(args, "s2_gap_full", None)
    successors = {}
    if args.successors:
        check_input(args.successors)
        source = json.loads(args.successors.read_bytes())
        if not isinstance(source, dict):
            raise ValueError("Expected a resolved successor map")
        successors = source.get("successor", source)
        if not isinstance(successors, dict) or any(not isinstance(v, str) or not v for v in successors.values()):
            raise ValueError("Expected a resolved successor map")
    report: Row = {
        "tau": TAU,
        "draws": DRAWS,
        "seed": 0,
        "retrieval": args.retrieval,
        "systems": named(args.system),
        "ensembles": ensembles,
        "pareto": args.pareto,
        "seed_groups": seeds,
        "sha256": {},
        "suites": {},
    }
    from .cascade import validate_routed_blend_weight, validate_routing_sharpen, validate_second_reader_band

    blend_w = validate_routed_blend_weight(getattr(args, "routed_blend_weight", 0.0))
    routing_a = validate_routing_sharpen(getattr(args, "routing_sharpen", 1.0))
    band2 = validate_second_reader_band(getattr(args, "second_reader_band", None))
    if args.successors:
        report["successors_sha256"] = digest(args.successors)
    if blend_w > 0.0:
        report["routed_blend_weight"] = blend_w
    if routing_a != 1.0:
        report["routing_sharpen"] = routing_a
    if band2 is not None:
        report["second_reader_band"] = list(band2)
    if full is not None:
        report["s2_gap_full_sha256"] = digest(full)
    parts = (*SUITES, "s2_gap_full") if full is not None else SUITES
    for part in parts:
        data = suite(args.bench, part, full=full)
        files = {name: p / f"{part}.jsonl" for name, p in paths.items()}
        report["sha256"][part] = {name: digest(path) for name, path in files.items()}
        if args.retrieval:
            scores = {name: retrieval(data.gold, aligned(data.gold, path), successors) for name, path in files.items()}
        else:
            scores = readers(
                data.gold,
                files,
                ensembles,
                args.pareto,
                successors=successors,
                routed_blend_weight=blend_w,
                routing_sharpen=routing_a,
                second_reader_band=band2,
            )
        cells = summarize(data, scores, pairs, seeds)
        if part == "old_test":
            cells["micro"] = cells["all"]
        report["suites"][part] = cells
    if args.gate_b:
        pair = "-".join(args.gate_b)
        old = report["suites"]["old_test"]["all"]["complete@8"]["pairs"][pair]
        pdf = report["suites"]["s2_gap_dev"]["pdf"]["complete@8"]["pairs"][pair]
        report["gate_b"] = gate_b(old, pdf) | {"pair": pair}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--system", action="append", metavar="NAME=DIR", required=True)
    parser.add_argument("--pair", action="append", nargs=2, default=[], metavar=("LEFT", "RIGHT"))
    parser.add_argument("--ensemble", action="append", default=[], metavar="NAME=Q1,Q2")
    parser.add_argument("--seeds", action="append", default=[], metavar="NAME=S1,S2,S3")
    parser.add_argument("--pareto", nargs=3, metavar=("MM", "Q1", "Q2"))
    parser.add_argument(
        "--routed-blend-weight", type=float, default=0.0, help="Stage-1 mmBERT logit blend weight on routed rows"
    )
    parser.add_argument(
        "--routing-sharpen",
        type=float,
        default=1.0,
        help="Optional routing-only Stage-1 mmBERT logit sharpening factor",
    )
    parser.add_argument("--second-reader-band", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"))
    parser.add_argument("--retrieval", action="store_true")
    parser.add_argument("--successors", type=Path, help="Resolved ROR successor map for all metrics")
    parser.add_argument(
        "--s2-gap-full", type=Path, metavar="GOLD_JSONL", help="Add the 1,945-row S2 development extension"
    )
    parser.add_argument("--gate-b", nargs=2, metavar=("RETR5_RR", "RETR4"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new report path")
    report = evaluate(args)
    with args.out.open("x", encoding="utf8") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
    print(json.dumps({s: r["all"] for s, r in report["suites"].items()}, indent=2))
    if "gate_b" in report:
        print(json.dumps(report["gate_b"]))
        if not report["gate_b"]["pass"]:
            raise SystemExit("STOP at Gate B")


if __name__ == "__main__":
    main()
