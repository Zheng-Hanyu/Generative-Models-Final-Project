"""Supplement a C1 neural tree with continuations from this request's committed prefix."""
import torch
import triton
import triton.language as tl


@triton.jit
def _locate(tokens, parents, depths, history, lengths, mapping, plans,
            STRIDE: tl.constexpr, S: tl.constexpr, N: tl.constexpr,
            WIDTH: tl.constexpr, WINDOW: tl.constexpr, MIN_MATCH: tl.constexpr,
            CAP: tl.constexpr):
    root = tl.program_id(0)
    state = tl.load(mapping)
    length = tl.load(lengths + state)
    row = history + state * STRIDE
    # Each lane is a possible end of a historical occurrence. At least one
    # subsequent committed token must be available as a proposal.
    end = length - 2 - tl.arange(0, WINDOW)
    valid = end >= 0
    matches = tl.full((WINDOW,), 0, tl.int32)
    current = root
    for j in tl.static_range(8):
        tok = tl.load(tokens + tl.maximum(current, 0)).to(tl.int32)
        pos = length - 1 + current
        prior = tl.load(row + pos, (current < 0) & (pos >= 0), other=-1)
        query = tl.where(current >= 0, tok, prior)
        observed = tl.load(row + end - j, end >= j, other=-2)
        valid = valid & (query == observed) & (query >= 0)
        matches += valid.to(tl.int32)
        parent = tl.load(parents + tl.maximum(current, 0)).to(tl.int32)
        current = tl.where(current >= 0, parent, current - 1)
    # Prefer long matches, then available continuation, then recency.
    avail = tl.minimum(S, length - 1 - end)
    key = tl.where(matches >= MIN_MATCH,
                   (matches * (S + 1) + avail) * (WINDOW + 1)
                   + WINDOW - tl.arange(0, WINDOW), 0)
    idx = tl.argmax(key, 0)
    best = tl.max(key, 0)
    start = length - 1 - idx
    matched = best // (WINDOW + 1) // (S + 1)
    node = root
    depth = tl.load(depths + root).to(tl.int32)
    nodes = tl.arange(0, WIDTH)
    all_parents = tl.load(parents + nodes, nodes < N, other=-2)
    all_tokens = tl.load(tokens + nodes, nodes < N, other=-2)
    found = best > 0
    position = start
    # Reuse the shared prefix, and propose only the missing suffix.
    for j in range(S):
        candidate = tl.load(row + position, position < length, other=-3)
        child = tl.max(tl.where((all_parents == node) & (all_tokens == candidate), nodes, -1), 0)
        advance = found & (child >= 0) & (position < length) & (depth < S)
        node = tl.where(advance, child, node)
        depth += advance.to(tl.int32)
        position += advance.to(tl.int32)
        found = advance
    count = tl.maximum(0, tl.minimum(tl.minimum(CAP, length - position),
                                      tl.minimum(S - depth, N - 1 - node)))
    # Prefer stronger suffix evidence and earlier (higher priority) parents.
    priority = tl.where((best > 0) & (count > 0),
                        128 * matched + 4 * tl.minimum(count, 8) - 5 * root, 0)
    out = plans + root * 4
    tl.store(out, priority)
    tl.store(out + 1, node)
    tl.store(out + 2, position)
    tl.store(out + 3, count)


@triton.jit
def _splice(tokens, parents, depths, history, mapping, plans,
            STRIDE: tl.constexpr, N: tl.constexpr, ROOTS: tl.constexpr,
            BLOCK: tl.constexpr):
    roots = tl.arange(0, ROOTS)
    priorities = tl.load(plans + roots * 4)
    winner = tl.argmax(priorities, 0)
    plan = plans + winner * 4
    parent = tl.load(plan + 1)
    pos = tl.load(plan + 2)
    count = tl.load(plan + 3)
    cut = N - count
    depth = tl.load(depths + parent)
    lane = tl.arange(0, BLOCK)
    active = (tl.max(priorities, 0) > 0) & (lane < count)
    start = tl.load(mapping) * STRIDE + pos
    next_tok = tl.load(history + start + lane, active, other=0)
    tl.store(tokens + cut + lane, next_tok, active)
    tl.store(parents + cut + lane, tl.where(lane == 0, parent, cut + lane - 1), active)
    tl.store(depths + cut + lane, depth + lane + 1, active)


def supplement(tree, request, mapping, slots, roots):
    if tree.tokens.shape[0] != 1:
        return
    history = request.all_token_ids.gpu
    n = tree.tokens.size(1)
    plans = torch.empty((roots, 4), dtype=torch.int32, device=tree.tokens.device)
    _locate[(roots,)](tree.tokens, tree.parents, tree.depths, history,
                      request.total_len.gpu, mapping, plans, history.stride(0),
                      slots, n, triton.next_power_of_2(n), 1024, 3, 10)
    _splice[(1,)](tree.tokens, tree.parents, tree.depths, history, mapping, plans,
                  history.stride(0), n, roots, 16)
