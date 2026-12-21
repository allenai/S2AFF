"""Train the set-point-free Qwen3 LoRA or mmBERT reader on hard labels."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import CARD_TOKENS, LIST_SIZES, SEED, adapters, h2, qcards, training
from .data import training_data
from .io import attach_lists, digest
from .reader import MMBERT, QWEN, Inputs, ListInput, Reader, batches, steps


def denominator(groups: list[list[ListInput]], norm: str) -> float:
    """Normalize the whole optimizer step, including its last partial microbatch."""
    if norm == "lists":
        return sum(x.sample_weight for group in groups for x in group)
    if norm == "candidates":
        return sum(sum(x.weights) * x.sample_weight for group in groups for x in group)
    raise ValueError("Unknown BCE normalization")


def loss_sum(logits: Tensor, batch: list[ListInput], norm: str) -> Tensor:
    """Former links weigh twice as much as negatives and optional links carry zero loss.

    Apply the S2 weight outside each per-list mean so it does not cancel.
    """
    targets = logits.new_tensor([y for x in batch for y in x.targets], dtype=torch.float32)
    if norm == "candidates":
        weights = logits.new_tensor([w * x.sample_weight for x in batch for w in x.weights], dtype=torch.float32)
        return F.binary_cross_entropy_with_logits(logits.float(), targets, weight=weights, reduction="sum")
    if norm != "lists":
        raise ValueError("Unknown BCE normalization")
    weights = logits.new_tensor([w for x in batch for w in x.weights], dtype=torch.float32)
    each = F.binary_cross_entropy_with_logits(logits.float(), targets, weight=weights, reduction="none")
    sizes = [len(x.ends) for x in batch]
    totals = torch.stack([part.sum() for part in weights.split(sizes)])
    sums = torch.stack([part.sum() for part in each.split(sizes)])
    scale = logits.new_tensor([x.sample_weight for x in batch], dtype=torch.float32)
    return (sums / totals.clamp_min(1) * scale).sum()


def update(
    model: Reader,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    groups: list[list[ListInput]],
    norm: str,
) -> float:
    """Accumulate gradients with at most four logged retries for fp16 loss-scale overflow."""
    weight = denominator(groups, norm)
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("No usable targets in this optimizer step")
    for attempt in range(5):
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=model.head.weight.device)
        for batch in groups:
            loss = loss_sum(model(batch), batch, norm) / weight
            total += loss.detach()
            scaler.scale(loss).backward()
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite reader loss")
        scaler.unscale_(opt)
        grad = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(grad):
            scaler.step(opt)
            scaler.update()
            return total.item()
        if not scaler.is_enabled() or attempt == 4:
            raise FloatingPointError("Nonfinite reader gradients")
        scaler.update(new_scale=scaler.get_scale() * 0.5)
        print(f"Retry {attempt + 1}/4 after gradient overflow, scale={scaler.get_scale()}", flush=True)
    raise AssertionError("Unreachable")


def train(args: argparse.Namespace) -> None:
    """Run the requested seed and save only its final weights."""
    lora = args.model == QWEN
    if args.arm not in ("teacher", "clean_no_s2", "clean_h1_s2", *h2.ARMS) or (args.arm == "teacher") != (
        args.pseudo is None
    ):
        raise ValueError("Only the Stage-0 teacher is trained without clean pseudo-labels")
    balanced = getattr(args, "h2", None)
    if (args.arm in h2.ARMS) != (balanced is not None):
        raise ValueError("Balanced reader arms require their own --h2 file")
    if balanced is not None and (args.seed not in (SEED, SEED + 1) or (lora and args.bce_norm != "candidates")):
        raise ValueError("Invalid H2 seed or Qwen normalization")
    if (args.arm == "teacher" and not lora) or (args.arm == "teacher" or not lora) and args.seed == SEED + 2:
        raise ValueError("Invalid model or seed for the selected arm")
    if not lora and args.bce_norm != "lists":
        raise ValueError("mmBERT uses per-list BCE")
    cfg = training.start(args, args.seed)
    if balanced is None:
        data = training_data(args.gold, args.pseudo, include_s2=args.arm != "clean_no_s2")
        data = attach_lists(data, args.lists)
    else:
        data = h2.load(balanced, args.arm, args.gold, args.pseudo, args.lists)
        cfg.update(h2_sha256=digest(balanced), guard_sha256=digest(balanced.parent / "guard.json"))
    if args.smoke:
        data = random.Random(args.seed).sample(data, args.smoke)
    needed = {c for r in data for c in r["candidates"] + r["required"]}
    table = qcards.Table(args.rich, only=needed)
    reader, builder = Reader.load(args.model, args.base, table)
    inputs = Inputs(builder, data)
    rate = 1e-4 if lora else 2e-5
    cfg.update(
        model=args.model,
        arm=args.arm,
        cards="qcards",
        card_tokens=CARD_TOKENS,
        readout="slots" if lora else "card",
        loss="bce",
        bce_norm=args.bce_norm,
        lr=rate,
        amp="bf16" if lora else "fp16",
        list_sizes=LIST_SIZES,
        token_budget=3072,
        lists_per_step=32,
        rich_sha256=digest(args.rich),
        lists_sha256=digest(args.lists),
        rows=len(data),
    )
    if lora:
        adapters.apply(reader)
        cfg.update(
            adapter="lora",
            adapter_rank=adapters.RANK,
            adapter_alpha=adapters.ALPHA,
            adapter_dropout=adapters.DROPOUT,
        )
    reader.to(args.device).train()
    opt = training.optimizer(reader, rate)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=args.device == "cuda" and not lora)
    total = math.ceil(len(data) / 32) * cfg["epochs"]
    done = 0
    for epoch in range(cfg["epochs"]):
        groups = batches(inputs, 3072, 8, random.Random(args.seed + epoch))
        for step in steps(groups, 32):
            lr = training.schedule(rate, done, total)
            opt.param_groups[0]["lr"] = lr
            value = update(reader, opt, scaler, step, args.bce_norm)
            done += 1
            training.step_log(args.out, cfg, done, lr, value, epoch + 1, sum(map(len, step)))
    if done != total:
        raise RuntimeError("Incomplete reader training")
    state = adapters.trainable_state(reader) if lora else reader.state_dict()
    training.checkpoint(args.out, cfg, done, state, adapter=lora)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    training.common(parser)
    parser.add_argument("--model", choices=(QWEN, MMBERT), required=True)
    parser.add_argument("--arm", choices=("teacher", "clean_no_s2", "clean_h1_s2", *h2.ARMS), required=True)
    parser.add_argument("--h2", type=Path, help="Audited H2 arm file next to guard.json and provenance.json")
    parser.add_argument("--seed", type=int, choices=(SEED, SEED + 1, SEED + 2), required=True)
    parser.add_argument("--bce-norm", choices=("lists", "candidates"), required=True)
    parser.add_argument("--rich", type=Path, required=True)
    parser.add_argument("--lists", type=Path, required=True, help="Exact-coverage cross-fit JSONL")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
