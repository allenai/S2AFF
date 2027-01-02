"""Fixed inference shapes for reproducible low-precision GPU reductions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator


def fixed_batches(
    lengths: Iterable[tuple[int, int]], *, multiple: int, budget: int, size: int, limit: int | None = None
) -> Iterator[tuple[list[int], int, int]]:
    """Group (token count, readout count) pairs and yield real indices, padded rows and width.

    CUDA can select different reductions for different matrix shapes. An attention
    mask containing only valid tokens can also select a different SDPA kernel.
    Pad aligned sequences into the next bucket where possible. At the limit
    keep fully occupied rows separate. The readout count fixes the head shape.
    """
    groups: dict[tuple[int, bool, int], list[int]] = defaultdict(list)
    for i, (length, outputs) in enumerate(lengths):
        width = (length + multiple - 1) // multiple * multiple
        if width == length and width < budget and (limit is None or width + multiple <= limit):
            width += multiple
        groups[width, length == width, outputs].append(i)
    for (width, _, _), indices in groups.items():
        height = max(1, min(size, budget // width))
        for start in range(0, len(indices), height):
            yield indices[start : start + height], height, width
