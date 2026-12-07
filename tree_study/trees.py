"""Parent-conditioned lattices and GPU tree construction, with the anchor at node zero."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from dspine_suffix_memory import suffix_key, bucket


@dataclass
class Tree:
    tokens: torch.Tensor
    parents: torch.Tensor
    depths: torch.Tensor
    scores: torch.Tensor | None = None

    def host(self):
        return (
            torch.stack((self.tokens, self.parents, self.depths), dim=-1).cpu().tolist()
        )


@triton.jit
def _grow(
    ids,
    ordered,
    logp,
    full_logp,
    ancestor,
    branch_table,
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
    SPINE: tl.constexpr,
    HISTORY_PENALTY: tl.constexpr,
    DEPTH_PENALTY: tl.constexpr,
    ANCESTORS: tl.constexpr,
    K_BLOCK: tl.constexpr,
    FIT_BRANCH: tl.constexpr,
    COVER_DEPTH: tl.constexpr,
    COVER_OFF: tl.constexpr,
    memory_keys, memory_values, MEMORY_ORDER: tl.constexpr, MEMORY_MASS: tl.constexpr,
    node_scores=None,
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
    if HISTORY_PENALTY != 0.0 or COVER_OFF:
        off_path = offsets % C != 0
    if FIT_BRANCH:
        ages = (offsets % C != 0).to(tl.int32)
    if MEMORY_ORDER:
        upstream = tl.full((P,), 0, tl.int64) + tl.load(anchor + b)
        upstream2 = upstream
        external = tl.full((P,), -1, tl.int64)
    if ANCESTORS:
        previous_ranks = tl.full((P,), 0, tl.int32)
    for i in range(1, N):
        if FIXED:
            choice = i - 1
        else:
            choice = tl.where(
                i <= SPINE, (i - 1) * C, tl.argmax(frontier, 0, tie_break_left=True)
            )
        if COVER_DEPTH:
            if i >= N - 4:
                # At most one child per original deep leaf. New tail nodes
                # cannot consume the remaining slots by forming a single chain.
                eligible = (offsets % C == 0) & (offsets // C < N - 4) & (levels >= COVER_DEPTH)
                if COVER_OFF:
                    eligible = eligible & off_path
                covered = tl.where(eligible, frontier, -float("inf"))
                allowed = tl.max(covered, 0) >= tl.max(frontier, 0) - 1.25
                choice = tl.where(allowed, tl.argmax(covered, 0, tie_break_left=True), choice)
        rank = tl.sum(tl.where(offsets == choice, ranks, 0), 0)
        depth = tl.sum(tl.where(offsets == choice, levels, 0), 0)
        score = tl.max(tl.where(offsets == choice, frontier, -float("inf")), 0)
        if node_scores is not None:
            tl.store(node_scores + b * N + i, score)
        token = tl.load(ids + (b * S + depth - 1) * K + rank)
        if MEMORY_ORDER:
            forced = tl.sum(tl.where(offsets == choice, external, 0), 0)
            token = tl.where(forced >= 0, forced, token)
        tl.store(tokens + b * N + i, token)
        tl.store(parents + b * N + i, choice // C)
        tl.store(depths + b * N + i, depth)
        new = (offsets // C == i) & (depth < S)
        src = ((b * S + depth) * K + rank) * C + offsets % C
        child = tl.load(logp + src, mask=new, other=-float("inf"))
        child_rank = tl.load(ordered + src, mask=new, other=0)
        if MEMORY_ORDER:
            prev = tl.sum(tl.where(offsets == choice, upstream, 0), 0)
            old = tl.sum(tl.where(offsets == choice, upstream2, 0), 0)
            key = suffix_key(old, prev, token, MEMORY_ORDER)
            idx = bucket(key)
            hit = (depth >= MEMORY_ORDER - 1) & (depth < S) & (tl.load(memory_keys + idx) == key)
            label = tl.load(memory_values + idx).to(tl.int64)
            local = tl.arange(0, C)
            loc = ((b * S + depth) * K + rank) * C + local
            candidates = tl.load(ordered + loc, depth < S, other=0)
            words = tl.load(ids + (b * S + depth) * K + candidates, depth < S, other=-1)
            already = tl.sum((words == label).to(tl.int32), 0) > 0
            wide = tl.arange(0, K_BLOCK)
            matches = tl.load(ids + (b * S + depth) * K + wide,
                              (depth < S) & (wide < K), other=-1) == label
            found = tl.sum(matches.to(tl.int32), 0) > 0
            mem_rank = tl.where(found, tl.argmax(matches.to(tl.int32), 0), K - 1)
            base = tl.load(full_logp + ((b * S + depth) * K + rank) * K + mem_rank,
                           hit & found, other=-float("inf"))
            mixed = tl.log((1. - MEMORY_MASS) * tl.exp(base) + MEMORY_MASS)
            is_label = tl.load(ids + (b * S + depth) * K + child_rank, new, other=-1) == label
            normal = tl.log((1. - MEMORY_MASS) * tl.exp(child) + tl.where(is_label, MEMORY_MASS, 0.))
            promote = hit & ~already & (offsets % C == C - 1) & (mixed > normal)
            child = tl.where(hit, tl.where(promote, mixed, normal), child)
            child_rank = tl.where(promote, mem_rank, child_rank)
            external = tl.where(new, tl.where(promote & ~found, label, -1), external)
            upstream = tl.where(new, token, upstream)
            upstream2 = tl.where(new, prev, upstream2)
        if FIT_BRANCH:
            age = tl.sum(tl.where(offsets == choice, ages, 0), 0)
            local = tl.arange(0, C)
            base = ((b * S + depth) * K + rank) * C
            p = tl.exp(tl.load(logp + base + local, depth < S, other=-float("inf")))
            best_p = tl.max(p, 0)
            depth_bin = (depth >= 3).to(tl.int32) + (depth >= 7).to(tl.int32)
            confidence = (best_p >= .50).to(tl.int32) + (best_p >= .85).to(tl.int32)
            group = ((depth_bin * 3 + age) * 3 + confidence) * 4
            rank_group = tl.where(local == 0, 0, tl.where(local < 3, 1, 2))
            log_gains = tl.load(branch_table + group + rank_group)
            tail = tl.maximum(0., 1. - tl.sum(p, 0))
            corrected_mass = tl.sum(p * tl.exp(log_gains), 0) + tail * tl.exp(tl.load(branch_table + group + 3))
            normalizer = tl.log(tl.maximum(1., corrected_mass))
            j = offsets % C
            shift = tl.load(branch_table + group + tl.where(j == 0, 0, tl.where(j < 3, 1, 2)))
            child += tl.where(depth >= 3, shift - normalizer, 0.)
            child_age = tl.where(age > 0, tl.minimum(age + 1, 2), (j != 0).to(tl.int32))
            ages = tl.where(new, child_age, ages)
        next_score = score + child
        if HISTORY_PENALTY != 0.0 or COVER_OFF:
            parent_off_path = tl.sum(
                tl.where(offsets == choice, off_path.to(tl.int32), 0), 0
            ) != 0
            next_score -= tl.where(parent_off_path, HISTORY_PENALTY, 0.0)
            off_path = tl.where(new, parent_off_path | (offsets % C != 0), off_path)
        if ANCESTORS:
            grandparent = tl.sum(tl.where(offsets == choice, previous_ranks, 0), 0)
            repair = (depth >= 2) & (depth < S) & (grandparent > 0) & (grandparent <= ANCESTORS)
            location = ((b * S + depth) * ANCESTORS + grandparent - 1) * K
            index = tl.arange(0, K_BLOCK)
            delta = tl.load(ancestor + location + index, repair & (index < K), 0.0)
            row = ((b * S + depth) * K + rank) * K
            base = tl.load(full_logp + row + index, repair & (index < K), -float("inf"))
            log_z = tl.where(repair, tl.log(tl.sum(tl.exp(base + delta), 0)), 0.0)
            child_delta = tl.load(ancestor + location + child_rank, new & repair, 0.0)
            next_score += child_delta - log_z
            previous_ranks = tl.where(new, rank, previous_ranks)
        if DEPTH_PENALTY != 0.0:
            next_score -= tl.where(depth >= 3, DEPTH_PENALTY, 0.0)
        frontier = tl.where(
            new, next_score, tl.where(offsets == choice, -float("inf"), frontier)
        )
        ranks = tl.where(new, child_rank, ranks)
        levels = tl.where(new, depth + 1, levels)


@triton.jit
def _rank_edges(Logits, Ranks, Scores, STEPS: tl.constexpr, STRIDES: tl.constexpr,
                K: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    parent, depth, request = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    col = tl.arange(0, BLOCK)
    src = request * STRIDES[0] + depth * STRIDES[1] + parent * STRIDES[2]
    x = tl.load(Logits + src + col * STRIDES[3], col < K, -float("inf")).to(tl.float32)
    shifted = x - tl.max(x, 0)
    lp = shifted - tl.log(tl.sum(tl.exp(shifted), 0))
    # Order floating scores first, then prefer the smaller original rank.
    # Canonicalize signed zero so equal scores preserve their input order.
    bits = tl.where(lp == 0, 0., lp).to(tl.uint32, bitcast=True)
    ordered = bits ^ tl.where((bits >> 31) != 0, 0xffffffff, 0x80000000).to(tl.uint32)
    pair = (ordered.to(tl.uint64) << 32) | (BLOCK-1-col).to(tl.uint64)
    sorted_pair = tl.sort(pair, descending=True)
    rank = BLOCK-1-(sorted_pair & 0xffffffff).to(tl.int32)
    dst = ((request * STEPS + depth) * tl.num_programs(0) + parent) * C
    tl.store(Ranks + dst + col, rank, col < C)
    tl.store(Scores + dst + col, tl.gather(lp, rank, 0), col < C)


def build(
    ids, edges, anchor, mode, budget, branching, max_depth, reserve_spine=False,
    history_penalty=0.0, depth_penalty=0.0, ancestor=None, branch_table=None,
    cover_depth=0, cover_off=False, memory=None, memory_mass=0.0, keep_scores=False,
    raw_logits=False,
):
    """Edges are already normalized on the original lattice, before branching is capped."""
    if (
        mode not in ("fixed", "best")
        or budget < 1
        or max_depth < 1
        or not 1 <= branching <= ids.size(-1)
    ):
        raise ValueError("Invalid tree configuration")
    if branch_table is not None and branching != 8:
        raise ValueError("Calibrated rank groups require branching=8")
    steps = min(max_depth, ids.shape[1])
    count = min(budget, sum(branching**d for d in range(steps + 1)))
    ids = ids[:, :steps].contiguous()
    if ancestor is not None:
        ancestor = ancestor[:, :steps].contiguous()
        logp = edges[:, :steps].contiguous()
    else:
        logp = edges
    # Stable ordering makes equal-score children deterministic on both backends.
    if raw_logits:
        if ancestor is not None or memory is not None:
            raise ValueError("These corrections require full normalized edges")
        shape = (*edges[:, :steps].shape[:-1], branching)
        ranks = torch.empty(shape, dtype=torch.int32, device=edges.device)
        scores = torch.empty_like(ranks, dtype=torch.float32)
        _rank_edges[(edges.size(2), steps, edges.size(0))](
            edges, ranks, scores, steps, edges.stride(), edges.size(-1),
            branching, triton.next_power_of_2(edges.size(-1)))
    else:
        ranks = torch.argsort(edges[:, :steps], dim=-1, descending=True, stable=True)[
            ..., :branching
        ].contiguous()
        scores = edges[:, :steps].gather(-1, ranks).contiguous()
    shape = (ids.size(0), count)
    tree = Tree(
        *(torch.empty(shape, device=ids.device, dtype=torch.long) for _ in range(3))
    )
    if keep_scores:
        tree.scores = torch.zeros(shape, device=ids.device)
    _grow[(ids.size(0),)](
        ids,
        ranks.int(),
        scores,
        logp,
        logp if ancestor is None else ancestor,
        logp if branch_table is None else branch_table,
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
        min(steps, count // 2) if reserve_spine else 0,
        history_penalty,
        depth_penalty,
        0 if ancestor is None else ancestor.size(2),
        triton.next_power_of_2(ids.size(-1)),
        branch_table is not None,
        cover_depth,
        cover_off,
        logp if memory is None else memory.keys, logp if memory is None else memory.values,
        0 if memory is None else memory.order, memory_mass,
        node_scores=tree.scores,
    )
    return tree
