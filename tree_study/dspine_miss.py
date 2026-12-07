"""Locate the first failed edge on the verifier's actual greedy path."""
import torch
import triton
import triton.language as tl


@triton.jit
def _first_miss(ids, scores, tokens, parents, target, out,
                S: tl.constexpr, K: tl.constexpr, N: tl.constexpr, C: tl.constexpr):
    ranks = tl.arange(0, K)
    nodes = tl.arange(0, N)
    tree_ids = tl.load(tokens + nodes)
    links = tl.load(parents + nodes)
    node = 0
    rank = 0
    active = True
    miss_depth = S + 1
    reason = 3
    off_path = False
    left_main = False
    local_rank = -1
    for d in range(S):
        token = tl.load(target + node)
        row = tl.load(scores + (d * K + rank) * K + ranks)
        cand = tl.load(ids + d * K + ranks)
        chosen = cand == token
        available = tl.sum(chosen.to(tl.int32), 0) > 0
        idx = tl.argmax(chosen.to(tl.int32), 0)
        value = tl.max(tl.where(chosen, row, -float("inf")), 0)
        order = tl.sum(((row > value) | ((row == value) & (ranks < idx))).to(tl.int32), 0)
        child = tl.max(tl.where((links == node) & (tree_ids == token), nodes, -1), 0)
        stop = active & (child < 0)
        reason = tl.where(stop, tl.where(~available, 0, tl.where(order >= C, 1, 2)), reason)
        miss_depth = tl.where(stop, d + 1, miss_depth)
        left_main = tl.where(stop, off_path, left_main)
        local_rank = tl.where(stop & available, order + 1, local_rank)
        off_path = off_path | (active & (child >= 0) & (order > 0))
        node = tl.where(active & (child >= 0), child, node)
        rank = tl.where(active & (child >= 0), idx, rank)
        active = active & (child >= 0)
    tl.store(out, miss_depth)
    tl.store(out + 1, reason)
    tl.store(out + 2, left_main.to(tl.int32))
    tl.store(out + 3, local_rank)


def locate(ids, edges, tree, target, branching):
    n = tree.tokens.size(1)
    if n != triton.next_power_of_2(n):
        raise ValueError("First-miss diagnostics require a power-of-two C1 tree")
    out = torch.empty(4, dtype=torch.int32, device=ids.device)
    _first_miss[(1,)](ids, edges.contiguous(), tree.tokens, tree.parents, target, out,
                      ids.size(1), ids.size(2), n, branching)
    return out
