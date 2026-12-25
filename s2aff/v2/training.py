"""The fixed three-epoch optimizer schedule and weights-only run artifacts."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
import transformers
from torch import Tensor, nn

from . import SEED
from .io import Row, check_input, digest


def common(parser: argparse.ArgumentParser) -> None:
    """Shared arguments. There is no non-clean training path."""
    parser.add_argument("--clean-provenance", action="store_true", required=True)
    parser.add_argument("--base", required=True, type=Path, help="Local backbone snapshot")
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--pseudo", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New run directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", choices=[200], type=int)


def start(args: argparse.Namespace, seed: int = SEED) -> Row:
    """Seed all RNGs and fingerprint the inputs before any optimizer update."""
    if args.clean_provenance is not True:
        raise ValueError("Clean provenance is required")
    check_input(args.gold)
    if args.pseudo:
        check_input(args.pseudo)
    if seed not in (SEED, SEED + 1, SEED + 2) or args.smoke not in (None, 200):
        raise ValueError("Invalid training seed or smoke size")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    args.out.mkdir(parents=True, exist_ok=False)
    return {
        "seed": seed,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "epochs": 1 if args.smoke else 3,
        "smoke": args.smoke,
        "clean_provenance": True,
        "gold_sha256": digest(args.gold),
        "pseudo_sha256": digest(args.pseudo) if args.pseudo else None,
        "base_config_sha256": digest(args.base / "config.json"),
    }


def optimizer(model: nn.Module, lr: float) -> torch.optim.AdamW:
    """Keep moments only for trainable tensors."""
    return torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
        weight_decay=0.01,
        fused=next(model.parameters()).is_cuda,
    )


def schedule(lr: float, done: int, total: int) -> float:
    """Six percent linear warmup followed by linear decay."""
    warm = math.ceil(total * 0.06)
    if done < warm:
        return lr * ((done + 1) / warm)
    return lr * ((total - done) / (total - warm))


def step_log(out: Path, config: Row, step: int, lr: float, loss: float, epoch: int, count: int) -> None:
    """Write run settings once and one finite loss per completed optimizer step."""
    if step == 1:
        (out / "run.json").write_text(
            json.dumps({"command": sys.orig_argv, "config": config}, indent=2) + "\n", encoding="utf8"
        )
    data = {"step": step, "epoch": epoch, "rows": count, "loss": loss, "lr": lr}
    with (out / "train.jsonl").open("a", encoding="utf8") as f:
        print(json.dumps(data, allow_nan=False), file=f)
    if step == 1 or step % 10 == 0:
        print(json.dumps(data), flush=True)


def checkpoint(out: Path, config: Row, step: int, state: Mapping[str, Tensor], *, adapter: bool = False) -> None:
    """Save a full weights-only checkpoint or the small LoRA parameters, never moments."""
    tmp = out / "weights.tmp"
    key = "adapter" if adapter else "model"
    path = out / ("reader.adapter.pt" if adapter else "model.weights.pt")
    torch.save({"config": config, "step": step, key: state}, tmp)
    tmp.replace(path)
    (out / (path.name + ".sha256")).write_text(f"{digest(path)}  {path.name}\n", encoding="utf8")
    print(json.dumps({"steps": step, "bytes": path.stat().st_size, "artifact": path.name}), flush=True)
