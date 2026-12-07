"""Request-local probability calibration from previous verified tree nodes."""
import torch
import triton
import triton.language as tl


@triton.jit
def _bucket(depth, parent_rank, top_probability):
    depth_group = (depth >= 3).to(tl.int32) + (depth >= 7).to(tl.int32)
    conf = (top_probability >= 0.50).to(tl.int32) + (top_probability >= 0.85).to(tl.int32)
    return (depth_group * 2 + (parent_rank > 0).to(tl.int32)) * 3 + conf


@triton.jit
def _update(ids, probs, nodes, depths, target, counts, S: tl.constexpr, K: tl.constexpr):
    i = tl.program_id(0)
    d = tl.load(depths + i).to(tl.int32)
    if d >= S:
        return
    r = tl.arange(0, K)
    parent_token = tl.load(nodes + i)
    candidates = tl.load(ids + tl.maximum(0, d - 1) * K + r)
    parent = tl.where(d == 0, 0, tl.argmax((candidates == parent_token).to(tl.int32), 0))
    row = tl.load(probs + (d * K + parent) * K + r)
    best = tl.argmax(row, 0)
    p = tl.exp(tl.max(row, 0))
    tok = tl.load(target + i)
    actual = tl.load(ids + d * K + r) == tok
    top = tl.sum(((r == best) & actual).to(tl.int32), 0)
    other = tl.sum(actual.to(tl.int32), 0) - top
    base = counts + 4 * _bucket(d, parent, p)
    tl.atomic_add(base, top.to(tl.float32), sem="relaxed")
    tl.atomic_add(base + 1, other.to(tl.float32), sem="relaxed")
    tl.atomic_add(base + 2, p, sem="relaxed")
    tl.atomic_add(base + 3, 1.0 - p, sem="relaxed")


@triton.jit
def _apply(base, corrected, counts, K: tl.constexpr, PRIOR: tl.constexpr):
    i = tl.program_id(0)
    r = tl.arange(0, K)
    row = tl.load(base + i * K + r)
    best = tl.argmax(row, 0)
    p = tl.exp(tl.max(row, 0))
    stats = counts + 4 * _bucket(i // K, i % K, p)
    top_gain = tl.log((tl.load(stats) + PRIOR) / (tl.load(stats + 2) + PRIOR))
    alt_gain = tl.log((tl.load(stats + 1) + PRIOR) / (tl.load(stats + 3) + PRIOR))
    gain = tl.maximum(-1.25, tl.minimum(1.25, tl.where(r == best, top_gain, alt_gain)))
    # Keep this as a sub-probability estimate: some true next tokens fall
    # outside the shared shortlist, which matters when comparing depths.
    adjusted = row + gain
    excess = tl.log(tl.maximum(1.0, tl.sum(tl.exp(adjusted), 0)))
    tl.store(corrected + i * K + r, adjusted - excess)


class RequestCalibration:
    def __init__(self):
        self.request = None
        self.stats = None
        self.last = None

    def begin(self, request, device):
        if self.request != request or self.stats is None:
            self.request = request
            self.stats = torch.zeros((18, 4), device=device, dtype=torch.float32)
            self.last = None

    def score(self, ids, edges, prior):
        base = edges.contiguous()
        self.last = ids, base
        result = torch.empty_like(base)
        _apply[(ids.size(1) * ids.size(2),)](base, result, self.stats, ids.size(2), prior)
        return result

    def observe(self, tree, width, target):
        if self.last is None:
            return
        ids, base = self.last
        _update[(width,)](ids, base, tree.tokens, tree.depths, target, self.stats,
                          ids.size(1), ids.size(2))
        self.last = None
