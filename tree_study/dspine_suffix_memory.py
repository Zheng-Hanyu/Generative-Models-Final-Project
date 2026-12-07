"""Request-local target continuations observed on previously verified tree paths."""
import torch
import triton
import triton.language as tl


@triton.jit
def suffix_key(old, prev, token, ORDER: tl.constexpr):
    key = token.to(tl.int64)
    if ORDER >= 2:
        key = key | (prev.to(tl.int64) << 18)
    if ORDER >= 3:
        key = key | (old.to(tl.int64) << 36)
    return key


@triton.jit
def bucket(key):
    # Verify the full key on lookup, including all 54 bits for a trigram.
    return ((key ^ (key >> 11) ^ (key >> 22) ^ (key >> 37)) * 2654435761) & 4095


@triton.jit
def _observe(tokens, parents, depths, target, tickets, keys, values,
             clock, N: tl.constexpr, ORDER: tl.constexpr, WRITE: tl.constexpr):
    i = tl.arange(0, triton.next_power_of_2(N))
    depth = tl.load(depths + i, i < N, other=0)
    valid = (i < N) & (depth >= ORDER - 1)
    token = tl.load(tokens + i, valid, other=0)
    j = tl.maximum(0, tl.load(parents + i, valid, other=0))
    prev = tl.load(tokens + j)
    j = tl.maximum(0, tl.load(parents + j))
    old = tl.load(tokens + j)
    key = suffix_key(old, prev, token, ORDER)
    idx = bucket(key)
    # Within a round the earliest tree node has priority.
    ticket = clock * 64 + N - i
    if WRITE:
        won = valid & (tl.load(tickets + idx) == ticket)
        tl.store(keys + idx, key, won)
        label = tl.load(target + i, valid, other=0)
        tl.store(values + idx, label, won)
    else:
        tl.atomic_max(tickets + idx, ticket, valid, sem="relaxed")


class SuffixMemory:
    def __init__(self, device):
        self.keys = torch.full((4096,), -1, device=device, dtype=torch.int64)
        self.values = torch.zeros_like(self.keys, dtype=torch.int32)
        self.tickets = torch.zeros_like(self.values)
        self.request = None
        self.clock = 0
        self.order = 2

    def begin(self, request, order):
        if request != self.request or order != self.order:
            self.keys.fill_(-1)
            self.tickets.zero_()
            self.request, self.order, self.clock = request, order, 0

    def observe(self, tree, width, prediction):
        self.clock += 1
        args = (tree.tokens, tree.parents, tree.depths, prediction,
                self.tickets, self.keys, self.values, self.clock, width, self.order)
        _observe[(1,)](*args, False)
        _observe[(1,)](*args, True)
