"""Round-5 SPECTER3-base training, optionally holding out one of the two cross-fit folds."""

from __future__ import annotations

import argparse
import math
import random
from collections.abc import Iterable, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn

from . import SEED, training
from .data import GAP, training_data
from .io import Row, attach_lists, digest, rows, unique
from .retriever import (
    CARD_LIMIT,
    INSTRUCT,
    QUERY_LIMIT,
    REVISION,
    Retriever,
    fold_key,
    registry_passages,
    row_fold,
    tokenize,
)


def select(records: Iterable[Row], held_texts: Iterable[str], holdout: int | None = None) -> list[Row]:
    """Keep nonempty positives only. The synthetic former set belongs to reader training."""
    held = {fold_key(s) for s in held_texts}
    held.discard("")
    if holdout not in (None, 0, 1):
        raise ValueError("Unknown cross-fit fold")
    return [
        r
        for r in records
        if r["_source"] != "synth_former"
        and r["required"]
        and fold_key(r["string"]) not in held
        and (holdout is None or row_fold(r) != holdout)
    ]


def sample_cards(batch: Sequence[Row], available: set[str], rng: random.Random) -> list[str]:
    """Sample up to seven distinct hard negatives per query from nonwithdrawn records."""
    ids: dict[str, None] = {}
    for r in batch:
        if not set(r["required"]) <= available:
            raise ValueError("Unknown or withdrawn training positive")
        excluded = set(r["required"]) | set(r["optional"])
        eligible = [c for c in dict.fromkeys(r["candidates"]) if c in available and c not in excluded]
        ids.update(dict.fromkeys(r["required"]))
        ids.update(dict.fromkeys(rng.sample(eligible, min(7, len(eligible)))))
    return list(ids)


def info_nce(scores: Tensor, rows: Sequence[Row], ids: Sequence[str], temperature: float) -> Tensor:
    """Average positive-vs-negatives softmax losses within each row, then average rows.

    Every required ID gets its own target. All other required IDs and every
    optional ID are excluded from its denominator, regardless of which row
    contributed the passage. A row with no negatives contributes zero.
    """
    columns = {rid: j for j, rid in enumerate(ids)}
    targets: list[tuple[int, int]] = []
    masked: list[tuple[int, int]] = []
    counts: list[int] = []
    for i, row in enumerate(rows):
        required = dict.fromkeys(row["required"])
        targets.extend((i, columns[rid]) for rid in required)
        masked.extend((i, columns[rid]) for rid in row["optional"] if rid in columns)
        counts.append(len(required))
    logits = scores.float() / temperature
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask_rows, mask_cols = torch.tensor(targets + masked, device=scores.device).T
    mask[mask_rows, mask_cols] = True
    i, j = torch.tensor(targets, device=scores.device).T
    negatives = logits.masked_fill(mask, -torch.inf).index_select(0, i)
    positive = logits[i, j]
    losses = torch.cat((positive[:, None], negatives), dim=1).logsumexp(1) - positive
    return (losses / scores.new_tensor(counts)[i]).sum() / len(rows)


def train(args: argparse.Namespace) -> None:
    """Use the same v2 seed and contrastive batches for the full run and both folds."""
    if not args.pseudo or args.fold_key != "v2" or args.holdout not in (None, "0/2", "1/2"):
        raise ValueError("Round 5 requires clean pseudo-labels and v2 fold assignments")
    cfg = training.start(args)
    torch.use_deterministic_algorithms(True)
    data = training_data(args.gold, args.pseudo)
    gap = attach_lists([r for r in data if r["_source"] in GAP], args.gap_lists)
    gap_by_id = unique(gap)
    data = [gap_by_id.get(r["id"], r) for r in data]
    holdout = None if args.holdout is None else int(args.holdout[0])
    held = (r["string"] for path in args.held for r in rows(path))
    records = select(data, held, holdout)
    if args.smoke:
        records = random.Random(SEED).sample(records, args.smoke)
    if not records:
        raise ValueError("No eligible retriever positives")
    cards = registry_passages(args.passages)
    available = set(cards)
    needed = {c for r in records for c in r["candidates"] + r["required"] if c in available}
    model, tok = Retriever.load(args.base)
    cfg.update(
        base="specter3-base",
        spec={"revision": REVISION},
        query_limit=QUERY_LIMIT,
        card_limit=CARD_LIMIT,
        amp="bf16",
        fold_key=args.fold_key,
        withdrawn="drop",
        holdout=args.holdout,
        rows=len(records),
        passages_sha256=digest(args.passages),
        gap_lists_sha256=digest(args.gap_lists),
        lr=2e-5,
        rows_per_step=64,
        temperature=0.02,
        hard_negatives=7,
        token_budget=16384,
    )
    queries = tokenize(tok, [r["string"] for r in records], INSTRUCT, QUERY_LIMIT)
    keys = [rid for rid in cards if rid in needed]
    texts = [cards[rid]["text"] for rid in keys]
    passages = dict(zip(keys, tokenize(tok, texts, "", CARD_LIMIT), strict=True))
    model.to(args.device).train()
    opt = training.optimizer(model, cfg["lr"])
    total = math.ceil(len(records) / 64) * cfg["epochs"]
    done = 0
    for epoch in range(cfg["epochs"]):
        order = list(range(len(records)))
        random.Random(SEED + epoch).shuffle(order)
        for start in range(0, len(records), 64):
            indices = order[start : start + 64]
            batch = [records[i] for i in indices]
            ids = sample_cards(batch, available, random.Random(f"{SEED}:{done}"))
            seqs = [queries[i] for i in indices] + [passages[c] for c in ids]
            lr = training.schedule(cfg["lr"], done, total)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            vecs = model.encode(seqs, cfg["token_budget"])
            logits = vecs[: len(batch)] @ vecs[len(batch) :].T
            loss = info_nce(logits, batch, ids, cfg["temperature"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite retriever loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            done += 1
            training.step_log(args.out, cfg, done, lr, loss.item(), epoch + 1, len(batch))
    if done != total:
        raise RuntimeError("Incomplete retriever training")
    model.check_precision()
    training.checkpoint(args.out, cfg, done, model.state_dict())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    training.common(parser)
    parser.add_argument("--passages", type=Path, required=True)
    parser.add_argument("--gap-lists", type=Path, required=True, help="Bootstrap S2 rankings for hard negatives")
    parser.add_argument("--held", type=Path, nargs="*", default=[], help="Additional unsealed dev inputs")
    parser.add_argument("--holdout", choices=("0/2", "1/2"))
    parser.add_argument("--fold-key", choices=("v2",), default="v2")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
