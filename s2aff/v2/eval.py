"""Fixed-threshold reader and retrieval evaluation on the four unsealed suites."""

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
from .io import Row, candidates, rows, unique
from .provenance import COUNTS, SUITES

DRAWS = 2000
KS = (8, 12, 24)
Vector = NDArray[np.float64]
Mask = NDArray[np.intp]
Groups = list[Mask]
Scores = dict[str, Vector]


@dataclass
class Suite:
    """Rows and nonempty strata. A macro slice weights each source equally."""

    gold: list[Row]
    slices: dict[str, Groups]


def inputs(root: Path, name: str) -> list[Row]:
    """Read a named unsealed suite, with strict row and ID coverage."""
    if name not in COUNTS:
        raise ValueError("Unknown evaluation suite")
    path = root / ("prod/s2_gap/gold/dev_gold.jsonl" if name == "s2_gap_dev" else f"v2/data/{name}.jsonl")
    gold = list(rows(path))
    if len(unique(gold)) != COUNTS[name]:
        raise ValueError(f"Incomplete {name} gold")
    return gold


def suite(root: Path, name: str) -> Suite:
    """Build published slices from adjudications and source metadata, independent of predictions."""
    if name not in SUITES:
        raise ValueError("Unknown scoring suite")
    gold = inputs(root, name)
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
        if len(sources) != 11:
            raise ValueError("Missing old_test source")
        slices["macro"] = [np.asarray(indices, dtype=np.intp) for indices in sources.values()]
        nl = {
            "final:setpoint_affiliations|affiliations-" + r["id"]
            for r in rows(root / "sources/setpoint/affiliations/test.jsonl")
            if r["source"] == "openalex_non_latin"
        }
        add("setpoint_nl", (r["id"] in nl for r in gold), 673)
        add("former", (bool(r["former"]) for r in gold), 117)
    elif name == "s2_gap_dev":
        meta = unique(rows(root / "prod/s2_gap/train/metadata.jsonl"))
        add("pdf", (meta[r["id"]]["origin"] == "grobid.author_affiliation" for r in gold), 1066)
        add("non_latin", (bool(meta[r["id"]].get("script")) for r in gold), 616)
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


def exact(gold: Row, chosen: Iterable[str]) -> bool:
    """An exact set includes all required IDs and no disallowed IDs."""
    need = set(gold["required"])
    return need <= set(chosen) <= need | set(gold["optional"])


def accuracy(gold: Sequence[Row], answers: Iterable[Iterable[str]]) -> Scores:
    """Return per-row exact matches in percentage points for paired resampling."""
    hits = [exact(r, ids) for r, ids in zip(gold, answers, strict=True)]
    return {"exact": np.asarray(hits, dtype=np.float64) * 100.0}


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


def mean(values: Vector, groups: Groups) -> float:
    """Average source means for macro, or a single group for micro."""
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
            strata = [g[np.isfinite(values[g])] for g in groups]
            if any(not len(g) for g in strata):
                raise ValueError("Empty metric population")
            table = {name: mean(s[metric], strata) for name, s in scores.items()}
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
    gold: list[Row], files: Mapping[str, Path], ensembles: Mapping[str, list[str]], pareto: Sequence[str] | None
) -> dict[str, Scores]:
    """Score individual readers, aligned two-seed ensembles and the four fixed presets."""
    scores: dict[str, Scores] = {}
    needed = {s for group in ensembles.values() for s in group} | set(pareto or ())
    vectors = {}
    for name, path in files.items():
        raw = aligned(gold, path)
        if name in needed:
            vectors[name] = [prediction(r) for r in raw]
            scores[name] = accuracy(gold, (p.answer for p in vectors[name]))
        else:
            scores[name] = accuracy(gold, (answer(r) for r in raw))
    for name, members in ensembles.items():
        if name in scores or len(members) != 2 or len(set(members)) != 2:
            raise ValueError("Expected a distinct pair of seeds")
        a, b = members
        scores[name] = accuracy(gold, (average([p, q]).answer for p, q in zip(vectors[a], vectors[b], strict=True)))
    if pareto:
        if len(set(pareto)) != 3 or set(PRESETS) & scores.keys():
            raise ValueError("Presets need distinct reader inputs and unused output names")
        fast, one, two = (vectors[k] for k in pareto)
        for preset in PRESETS:
            scores[preset] = accuracy(
                gold, (offline(preset, f, [q, r]).answer for f, q, r in zip(fast, one, two, strict=True))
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
    from .io import digest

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
    successors = json.loads(args.successors.read_bytes()) if args.successors else {}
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
    for part in SUITES:
        data = suite(args.bench, part)
        files = {name: p / f"{part}.jsonl" for name, p in paths.items()}
        report["sha256"][part] = {name: digest(path) for name, path in files.items()}
        if args.retrieval:
            scores = {
                name: retrieval(data.gold, aligned(data.gold, path), successors.get("successor", successors))
                for name, path in files.items()
            }
        else:
            scores = readers(data.gold, files, ensembles, args.pareto)
        report["suites"][part] = summarize(data, scores, pairs, seeds)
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
    parser.add_argument("--retrieval", action="store_true")
    parser.add_argument("--successors", type=Path)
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
