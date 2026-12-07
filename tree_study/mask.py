"""Root paths, ancestor masks and convolution windows for packed verification."""

import triton
import triton.language as tl


@triton.jit
def _union(a, b):
    return a | b


@triton.jit
def layout(
    parent,
    depth,
    stable_depth,
    mask,
    window,
    paths,
    N: tl.constexpr,
    P: tl.constexpr,
    W: tl.constexpr,
    STEPS: tl.constexpr,
    LEAF_OUTPUTS: tl.constexpr = False,
    BATCHED: tl.constexpr = False,
    ancestors=None,
):
    if BATCHED:
        row = tl.program_id(0) * N
        if ancestors is not None:
            ancestors += row
        parent += row
        depth += row
        stable_depth += row
        mask += row * W
        window += row * 4
        paths += row * STEPS
    i = tl.arange(0, P)
    words = tl.arange(0, W)
    level = tl.load(depth + i, i < N, other=0).to(tl.int32)
    tl.store(stable_depth + i, level, i < N)
    node = i
    if LEAF_OUTPUTS and N > 32:
        tl.static_assert(W == 1 and N <= 64)
        bits = tl.zeros((P, W), tl.uint64)
    else:
        bits = tl.zeros((P, W), tl.uint32)
    for d in range(max(STEPS, 4)):
        valid = (i < N) & (node >= 0)
        if LEAF_OUTPUTS and N > 32:
            bits |= tl.where(valid[:, None],
                             tl.full((P, W), 1, tl.uint64) << (node[:, None] & 63), 0)
        else:
            shift = node[:, None] - 32 * words[None, :]
            bits |= tl.where(
                valid[:, None] & (shift >= 0) & (shift < 32),
                tl.full((P, W), 1, tl.uint32) << (shift & 31),
                0,
            )
        if d < 4:
            tl.store(window + i * 4 + 3 - d, node, i < N)
        tl.store(paths + i * STEPS + level - d, node, valid & (d < STEPS))
        prev = tl.load(parent + node, valid, other=-1).to(tl.int32)
        node = tl.where(node >= 0, prev, node - 1)
    if LEAF_OUTPUTS:
        # A node belongs to its last topological descendant, necessarily a
        # leaf. Subtract the union of all later paths to give every output
        # one writer even when siblings share a long prefix.
        tl.static_assert(W == 1 and N <= 64)
        path = bits.reshape(P)
        if ancestors is not None:
            tl.store(ancestors + i, path, i < N)
        suffix = tl.associative_scan(path, 0, _union, reverse=True)
        later = tl.gather(suffix, (i + 1) % P, 0)
        tl.store(mask + i, path & ~tl.where(i + 1 < N, later, 0), i < N)
    else:
        tl.store(mask + i[:, None] * W + words[None, :], bits, (i < N)[:, None])
