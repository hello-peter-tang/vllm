# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Order fresh NIXL Pull destinations before assigning logical positions."""

from collections import defaultdict, deque
from collections.abc import Sequence
from itertools import accumulate
from operator import attrgetter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock


def _run_lengths(ids: Sequence[int]) -> list[int]:
    lengths = []
    start = 0
    for i in range(1, len(ids)):
        if ids[i] != ids[i - 1] + 1:
            lengths.append(i - start)
            start = i
    if ids:
        lengths.append(len(ids) - start)
    return lengths


def paired_ranges(source: Sequence[int], destination: Sequence[int]) -> int:
    """Count logical ranges, not backend-specific descriptors."""
    return len(
        set(accumulate(_run_lengths(source))).union(
            accumulate(_run_lengths(destination))
        )
    )


def order_blocks(
    source: Sequence[int], blocks: list["KVCacheBlock"], mode: str
) -> None:
    """Reorder only the selected blocks. Never mutate the remote block list."""
    if len(blocks) < 2 or len(source) != len(blocks) or mode == "original":
        return
    blocks.sort(key=attrgetter("block_id"))
    if (
        mode == "ascending"
        or blocks[-1].block_id - blocks[0].block_id == len(blocks) - 1
    ):
        return
    src = _run_lengths(source)
    if len(src) == 1:
        return
    dst = _run_lengths([b.block_id for b in blocks])
    # An extra range is needed only where a destination run ends
    # strictly inside a source run.
    extra = len(set(accumulate(dst)).difference(accumulate(src)))
    if extra == max(0, len(dst) - len(src)):
        return

    available: dict[int, deque[int]] = defaultdict(deque)
    for i, length in enumerate(dst):
        available[length].append(i)
    slots: list[int | None] = []
    used = [False] * len(dst)
    for length in src:
        matches = available.get(length)
        index = matches.popleft() if matches else None
        slots.append(index)
        if index is not None:
            used[index] = True

    # Exact matches need no extra ranges. Score the remaining positions
    # before moving any blocks. A leftover run may span several gaps.
    remaining = [i for i, taken in enumerate(used) if not taken]
    gaps = (size for size, slot in zip(src, slots) if slot is None)
    cuts = set(accumulate(dst[i] for i in remaining))
    if len(cuts.difference(accumulate(gaps))) >= extra:
        return

    offsets = list(accumulate(dst, initial=0))
    unused = []
    for i in remaining:
        unused.extend(blocks[offsets[i] : offsets[i + 1]])
    result = []
    cursor = 0
    for length, slot in zip(src, slots):
        if slot is None:
            result.extend(unused[cursor : cursor + length])
            cursor += length
        else:
            result.extend(blocks[offsets[slot] : offsets[slot + 1]])
    blocks[:] = result
