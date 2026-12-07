"""Split-K tree attention for vLLM's packed [page, offset, KV head, K|V] cache.

Following SpecPilot D8, query heads sharing a KV head share a tile. Prefix
splits and the masked node tile produce mergeable softmax statistics. vLLM
supplies physical block IDs and slot_mapping directly, including at replay.
"""
import os

import torch
import triton
import triton.language as tl


DIRECT_ATTENTION = os.getenv("TREE_DIRECT_ATTENTION") == "1"


@triton.jit
def _partials(Q, KV, Table, Slots, Seq, Ancestors, Part, Stats,
              SQ0: tl.constexpr, SQ1: tl.constexpr, SB: tl.constexpr,
              SP: tl.constexpr, SH: tl.constexpr, PAGE: tl.constexpr,
              N: tl.constexpr, G: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr,
              SCALE: tl.constexpr, M: tl.constexpr, K: tl.constexpr, TN: tl.constexpr,
              HK: tl.constexpr, TABLE_STRIDE: tl.constexpr, NewK, NewV,
              SK0: tl.constexpr, SK1: tl.constexpr, SV0: tl.constexpr, SV1: tl.constexpr, Offsets,
              DirectOut, SO0: tl.constexpr, SO1: tl.constexpr):
    tile, split, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    request = head // HK
    head = head % HK
    start_row = request * N if Offsets is None else tl.load(Offsets + request)
    width = N if Offsets is None else tl.load(Offsets + request + 1) - start_row
    Q += start_row * SQ0
    Seq += request
    Slots += start_row
    Ancestors += start_row
    Table += request * TABLE_STRIDE
    r = tile * M + tl.arange(0, M)
    node = r // G
    d = tl.arange(0, D)
    q = tl.load(Q + node[:, None]*SQ0 + (head*G+r%G)[:, None]*SQ1 + d[None, :],
                node[:, None] < width, 0)
    high = tl.full((M,), -float("inf"), tl.float32)
    weight = tl.full((M,), 0, tl.float32)
    acc = tl.full((M, D), 0, tl.float32)
    if DirectOut is not None or split < SPLITS:
        length = tl.load(Seq) - width
        chunk = tl.cdiv(length, K * SPLITS) * K
        start = split * chunk
        end = tl.minimum(length, start + chunk)
        for base in range(start, end, K):
            pos = base + tl.arange(0, K)
            page = tl.load(Table + pos // PAGE, pos < end, 0).to(tl.int64)
            ptr = KV + (page * SB + (pos % PAGE) * SP)[:, None] + head * SH + d[None, :]
            k = tl.load(ptr, pos[:, None] < end, 0)
            v = tl.load(ptr + D, pos[:, None] < end, 0)
            scores = tl.where(pos[None, :] < end, tl.dot(q, tl.trans(k)) * SCALE, -float("inf"))
            new_high = tl.maximum(high, tl.max(scores, 1))
            p = tl.exp2(scores - new_high[:, None])
            rescale = tl.exp2(high - new_high)
            acc = acc * rescale[:, None] + tl.dot(p.to(v.dtype), v)
            weight = weight * rescale + tl.sum(p, 1)
            high = new_high
    if DirectOut is not None or split == SPLITS:
        j = tl.arange(0, TN)
        slot = tl.load(Slots + j, j < width, 0).to(tl.int64)
        ptr = KV + ((slot // PAGE)*SB + (slot % PAGE)*SP)[:, None] + head*SH + d[None, :]
        if NewK is None:
            k = tl.load(ptr, j[:, None] < width, 0)
            v = tl.load(ptr + D, j[:, None] < width, 0)
        else:
            row = start_row + j
            k = tl.load(NewK + row[:,None]*SK0 + head*SK1 + d[None,:], j[:,None]<width, 0)
            v = tl.load(NewV + row[:,None]*SV0 + head*SV1 + d[None,:], j[:,None]<width, 0)
            if tile == 0:
                tl.store(ptr, k, j[:,None]<width)
                tl.store(ptr + D, v, j[:,None]<width)
        word = tl.load(Ancestors + node, node < width, 1)
        visible = ((word[:, None].to(tl.uint64) >> j[None, :].to(tl.uint64)) & 1) != 0
        scores = tl.where(visible & (j[None, :] < width), tl.dot(q, tl.trans(k)) * SCALE, -float("inf"))
        old_high = high
        high = tl.maximum(old_high, tl.max(scores, 1))
        p = tl.exp2(scores - high[:, None])
        rescale = tl.exp2(old_high - high)
        weight = weight * rescale + tl.sum(p, 1)
        acc = acc * rescale[:, None] + tl.dot(p.to(v.dtype), v)
    if DirectOut is not None:
        dest = DirectOut + ((start_row + node) * SO0)[:, None] + ((head*G+r%G)*SO1)[:, None]
        tl.store(dest + d[None, :], acc / weight[:, None], node[:, None] < width)
    else:
        row = (tl.program_id(2) * tl.num_programs(0) + tile) * (SPLITS + 1) + split
        lane = tl.arange(0, M)
        tl.store(Part + (row*M + lane[:, None])*D + d[None, :], acc)
        tl.store(Stats + row*2*M + lane, high)
        tl.store(Stats + row*2*M + M + lane, weight)


@triton.jit
def _merge(Part, Stats, Out, SO: tl.constexpr, SH: tl.constexpr, N: tl.constexpr,
           G: tl.constexpr, D: tl.constexpr, TILES: tl.constexpr, S: tl.constexpr,
           M: tl.constexpr, B: tl.constexpr, HK: tl.constexpr, Offsets):
    r = tl.program_id(0)*B + tl.arange(0, B)
    head = tl.program_id(1)
    base = (head*TILES + r//M)*(S+1)
    request = head // HK
    start_row = request * N if Offsets is None else tl.load(Offsets + request)
    width = N if Offsets is None else tl.load(Offsets + request + 1) - start_row
    Out += start_row * SO
    head = head % HK
    d = tl.arange(0, D)
    maximum = tl.full((B,), -float("inf"), tl.float32)
    for i in tl.static_range(S+1):
        maximum = tl.maximum(maximum, tl.load(Stats + (base+i)*2*M + r%M))
    total = tl.full((B,), 0, tl.float32)
    acc = tl.full((B,D), 0, tl.float32)
    for i in tl.static_range(S+1):
        lse = tl.load(Stats + (base+i)*2*M + r%M)
        factor = tl.exp2(lse - maximum)
        total += factor * tl.load(Stats + (base+i)*2*M + M + r%M)
        acc += factor[:, None] * tl.load(Part + ((base+i)*M+r%M)[:, None]*D+d[None, :])
    tl.store(Out + (r//G)[:, None]*SO + (head*G+r%G)[:, None]*SH + d[None, :],
             acc / total[:, None], r[:, None] < width*G)


def forward(q, pages, table, slots, seq_lens, ancestors, scale, out, scratch, batch=1,
            new_k=None, new_v=None, offsets=None, max_width=None):
    n, heads, dim = q.shape
    n = n // batch if offsets is None else max_width
    kv_heads = pages.shape[2]
    group = heads // kv_heads
    m, k, splits = 32, 32, 4
    tiles = triton.cdiv(n * group, m)
    if DIRECT_ATTENTION:
        splits = 1
    key = (tiles, batch, kv_heads, dim, q.device)
    if not DIRECT_ATTENTION and key not in scratch:
        rows = batch * kv_heads * tiles * (splits + 1)
        scratch[key] = (torch.empty((rows, m, dim), device=q.device, dtype=torch.float32),
                        torch.empty((rows, 2, m), device=q.device, dtype=torch.float32))
    partials, stats = (None, None) if DIRECT_ATTENTION else scratch[key]
    _partials[(tiles, 1 if DIRECT_ATTENTION else splits+1, batch * kv_heads)](
        q, pages, table, slots, seq_lens, ancestors, partials, stats,
        q.stride(0), q.stride(1), *pages.stride()[:3], pages.shape[1], n, group, dim,
        splits, scale * 1.4426950408889634, m, k, max(16, triton.next_power_of_2(n)),
        kv_heads, table.stride(0), new_k, new_v,
        *(new_k.stride()[:2] if new_k is not None else (0, 0)),
        *(new_v.stride()[:2] if new_v is not None else (0, 0)), offsets,
        out if DIRECT_ATTENTION else None, *out.stride()[:2], num_warps=4, num_stages=2)
    if DIRECT_ATTENTION:
        return out
    _merge[(triton.cdiv(n*group, 8), batch * kv_heads)](partials, stats, out, *out.stride()[:2],
                                                       n, group, dim, tiles, splits, m, 8, kv_heads, offsets)
    return out
