"""Greedy path selection and batched cache compaction for packed tree verification."""

import torch
import triton
import triton.language as tl
from gdn_wy import replay


@triton.jit
def _select(
    token,
    parent,
    pred,
    path,
    emitted,
    count,
    rejected,
    N: tl.constexpr,
    P: tl.constexpr,
    PATH: tl.constexpr,
    Offsets=None,
):
    req = tl.program_id(0)
    token += req * N
    parent += req * N
    start = req * N if Offsets is None else tl.load(Offsets + req)
    width = N if Offsets is None else tl.load(Offsets + req + 1) - start
    pred += start
    path += req * PATH
    emitted += req * N
    count += req
    rejected += req
    i = tl.arange(0, P)
    tokens = tl.load(token + i, i < width, other=-1)
    parents = tl.load(parent + i, i < width, other=-2)
    node = 0
    length = 0
    while node >= 0:
        next_id = tl.load(pred + node)
        tl.store(path + length, node)
        tl.store(emitted + length, next_id)
        length += 1
        node = tl.max(tl.where((parents == node) & (tokens == next_id), i, -1), 0)
    tl.store(path + i, 0, (i >= length) & (i < PATH))
    tl.store(emitted + i, -1, (i >= length) & (i < N))
    tl.store(count, length)
    tl.store(rejected, width - length)


@triton.jit
def _state_copy(
    ptrs, path, count, S: tl.constexpr, SIZE: tl.constexpr, BLOCK: tl.constexpr
):
    layer = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    state = tl.load(ptrs + layer * 5).to(tl.pointer_type(tl.float32))
    slots = tl.load(ptrs + layer * 5 + 1).to(tl.pointer_type(tl.int32))
    last = tl.load(count) - 1
    leaf = tl.load(path + last)
    if last != leaf:
        src = tl.load(slots + leaf).to(tl.int64)
        dst = tl.load(slots + last).to(tl.int64)
        val = tl.load(state + src * S + i, i < SIZE, other=0)
        tl.store(state + dst * S + i, val, i < SIZE)


@triton.jit
def _conv_commit(
    ptrs,
    path,
    count,
    window,
    D: tl.constexpr,
    RECORD: tl.constexpr,
    SH: tl.constexpr,
    SD: tl.constexpr,
    ST: tl.constexpr,
    SX: tl.constexpr,
    BLOCK: tl.constexpr,
    LAYERS: tl.constexpr = 0,
    PATH: tl.constexpr = 0,
    N: tl.constexpr = 0,
    Offsets=None,
):
    layer = tl.program_id(0)
    if LAYERS:
        req = layer // LAYERS
        path += req * PATH
        count += req
        start = req * N if Offsets is None else tl.load(Offsets + req)
        window += start * 4
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slots = tl.load(ptrs + layer * RECORD + 1).to(tl.pointer_type(tl.int32))
    conv = tl.load(ptrs + layer * RECORD + 2).to(tl.pointer_type(tl.bfloat16))
    raw = tl.load(ptrs + layer * RECORD + 3).to(tl.pointer_type(tl.bfloat16))
    previous = tl.load(ptrs + layer * RECORD + 4).to(tl.pointer_type(tl.int32))
    last = tl.load(count) - 1
    leaf = tl.load(path + last)
    base = conv + tl.load(slots).to(tl.int64) * SH
    offset = tl.load(previous) - 1
    j = tl.arange(0, 4)
    source = tl.load(window + leaf * 4 + j)
    hist = tl.load(
        base + (offset + 3 + source[:, None]) * ST + col[None, :] * SD,
        (source[:, None] < 0) & (col[None, :] < D),
        other=0,
    )
    val = tl.load(
        raw + source[:, None] * SX + col[None, :],
        (source[:, None] >= 0) & (col[None, :] < D),
        other=0,
    )
    result = tl.where(source[:, None] < 0, hist, val)
    tl.debug_barrier()
    tl.store(
        base + (last + j[:, None] - 1) * ST + col[None, :] * SD,
        result,
        (j[:, None] > 0) & (col[None, :] < D),
    )


@triton.jit
def _kv_commit(
    ptrs,
    path,
    count,
    PAGE: tl.constexpr,
    SB: tl.constexpr,
    SP: tl.constexpr,
    SH: tl.constexpr,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
    LAYERS: tl.constexpr = 0,
    PATH: tl.constexpr = 0,
):
    layer = tl.program_id(0)
    if LAYERS:
        req = layer // LAYERS
        path += req * PATH
        count += req
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    cache = tl.load(ptrs + layer * 2).to(tl.pointer_type(tl.bfloat16))
    slots = tl.load(ptrs + layer * 2 + 1).to(tl.pointer_type(tl.int64))
    offset = (i // WIDTH) * SH + i % WIDTH
    for dest in range(1, tl.load(count)):
        source = tl.load(path + dest)
        if source != dest:
            src = tl.load(slots + source)
            dst = tl.load(slots + dest)
            val = tl.load(
                cache + src // PAGE * SB + src % PAGE * SP + offset,
                i < HEADS * WIDTH,
                other=0,
            )
            tl.store(
                cache + dst // PAGE * SB + dst % PAGE * SP + offset,
                val,
                i < HEADS * WIDTH,
            )
            tl.debug_barrier()


def select_and_commit(tree, n, pred, window, records, gdn_shape=None, max_path=None, tables=None):
    path, out, count, rejected = select_and_commit_batch(
        tree, n, pred, window, [records], gdn_shape, max_path, tables
    )
    return path[0], out, count, rejected


def pointer_tables(records, device):
    def table(kind):
        rows = [[t.data_ptr() for t in record[1:]] for layers in records
                for record in layers if record[0] == kind]
        return torch.tensor(rows, dtype=torch.int64, pin_memory=True).to(device, non_blocking=True)
    return table("gdn"), table("kv")


def select_and_commit_batch(tree, n, pred, window, records, gdn_shape, max_path, tables=None, offsets=None):
    dev = pred.device
    requests = len(records)
    path_width = max_path or n
    path = torch.empty((requests, path_width), device=dev, dtype=torch.int64)
    out = torch.empty((requests, n), device=dev, dtype=torch.int64)
    count = torch.empty(requests, device=dev, dtype=torch.int32)
    rejected = torch.empty_like(count)
    _select[(requests,)](
        tree.tokens,
        tree.parents,
        pred,
        path,
        out,
        count,
        rejected,
        n,
        triton.next_power_of_2(n),
        path_width,
        offsets,
    )
    recurrent = [r[1:] for layers in records for r in layers if r[0] == "gdn"]
    attention = [r[1:] for layers in records for r in layers if r[0] == "kv"]
    state, slots, conv, raw, previous = recurrent[0][:5]
    assert slots.dtype == previous.dtype == torch.int32 and state.dtype == torch.float32
    assert raw.dtype == conv.dtype == torch.bfloat16
    rp, kp = tables if tables is not None else pointer_tables(records, dev)
    recurrent_layers = len(recurrent) // requests if requests > 1 else 0
    if gdn_shape is None:
        assert requests == 1
        state_size = state[0].numel()
        _state_copy[(len(recurrent), triton.cdiv(state_size, 1024))](
            rp,
            path,
            count,
            state.stride(0),
            state_size,
            1024,
        )
    else:
        _, hv, _, v, *_ = gdn_shape
        bv = 16
        dt = recurrent[0][9]
        assert dt.dtype in (torch.bfloat16, torch.float32)
        replay[(len(recurrent), hv, v // bv)](
            rp,
            path,
            count,
            *gdn_shape,
            bv,
            dt.dtype == torch.float32,
            LAYERS=recurrent_layers,
            PATH=path_width,
            PREPARED=len(recurrent[0]) == 12,
            enable_fp_fusion=False,
        )
    d = raw.shape[-1]
    _conv_commit[(len(recurrent), triton.cdiv(d, 128))](
        rp,
        path,
        count,
        window,
        d,
        len(recurrent[0]),
        *conv.stride(),
        raw.stride(0),
        128,
        LAYERS=recurrent_layers,
        PATH=path_width,
        N=n,
        Offsets=offsets,
    )
    pages, loc = attention[0]
    assert (
        loc.dtype == torch.int64
        and pages.dtype == torch.bfloat16
        and pages.stride(-1) == 1
    )
    _, page, heads, width = pages.shape
    _kv_commit[(len(attention), triton.cdiv(width * heads, 128))](
        kp,
        path,
        count,
        page,
        *pages.stride()[:3],
        width,
        heads,
        128,
        LAYERS=len(attention) // requests if requests > 1 else 0,
        PATH=path_width,
    )
    return path, out, count, rejected
