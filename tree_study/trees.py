"""Parent-conditioned lattices and GPU tree construction, with the anchor at node zero."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass
class Tree:
    tokens: torch.Tensor
    parents: torch.Tensor
    depths: torch.Tensor

    def host(self):
        return (
            torch.stack((self.tokens, self.parents, self.depths), dim=-1).cpu().tolist()
        )


@triton.jit
def _grow(
    ids,
    ordered,
    logp,
    anchor,
    tokens,
    parents,
    depths,
    S: tl.constexpr,
    K: tl.constexpr,
    C: tl.constexpr,
    N: tl.constexpr,
    P: tl.constexpr,
    FIXED: tl.constexpr,
):
    # One CTA per request. Frontier entries encode parent node and conditional child rank.
    b = tl.program_id(0)
    offsets = tl.arange(0, P)
    tl.store(tokens + b * N, tl.load(anchor + b))
    tl.store(parents + b * N, -1)
    tl.store(depths + b * N, 0)
    row = b * S * K * C
    frontier = tl.load(logp + row + offsets, mask=offsets < C, other=-float("inf"))
    ranks = tl.load(ordered + row + offsets, mask=offsets < C, other=0)
    levels = tl.full((P,), 1, tl.int32)
    for i in range(1, N):
        if FIXED:
            choice = i - 1
        else:
            choice = tl.argmax(frontier, 0, tie_break_left=True)
        rank = tl.sum(tl.where(offsets == choice, ranks, 0), 0)
        depth = tl.sum(tl.where(offsets == choice, levels, 0), 0)
        score = tl.max(tl.where(offsets == choice, frontier, -float("inf")), 0)
        token = tl.load(ids + (b * S + depth - 1) * K + rank)
        tl.store(tokens + b * N + i, token)
        tl.store(parents + b * N + i, choice // C)
        tl.store(depths + b * N + i, depth)
        new = (offsets // C == i) & (depth < S)
        src = ((b * S + depth) * K + rank) * C + offsets % C
        child = tl.load(logp + src, mask=new, other=-float("inf"))
        child_rank = tl.load(ordered + src, mask=new, other=0)
        frontier = tl.where(
            new, score + child, tl.where(offsets == choice, -float("inf"), frontier)
        )
        ranks = tl.where(new, child_rank, ranks)
        levels = tl.where(new, depth + 1, levels)


def build(ids, edges, anchor, mode, budget, branching, max_depth):
    """Edges are already normalized on the original lattice, before branching is capped."""
    if (
        mode not in ("fixed", "best")
        or budget < 1
        or max_depth < 1
        or not 1 <= branching <= ids.size(-1)
    ):
        raise ValueError("Invalid tree configuration")
    steps = min(max_depth, ids.shape[1])
    count = min(budget, sum(branching**d for d in range(steps + 1)))
    ids = ids[:, :steps].contiguous()
    # Stable ordering makes equal-score children deterministic on both backends.
    ranks = torch.argsort(edges[:, :steps], dim=-1, descending=True, stable=True)[
        ..., :branching
    ].contiguous()
    scores = edges[:, :steps].gather(-1, ranks).contiguous()
    shape = (ids.size(0), count)
    tree = Tree(
        *(torch.empty(shape, device=ids.device, dtype=torch.long) for _ in range(3))
    )
    _grow[(ids.size(0),)](
        ids,
        ranks.int(),
        scores,
        anchor.contiguous(),
        tree.tokens,
        tree.parents,
        tree.depths,
        steps,
        ids.size(-1),
        branching,
        count,
        triton.next_power_of_2(count * branching),
        mode == "fixed",
    )
    return tree
