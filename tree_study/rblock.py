"""Batch 17–24 DFlash2 query packing for vLLM's paged FlashAttention."""
from dataclasses import replace

import torch
import triton
import triton.language as tl


MIX = {17: (13, 4), 18: (10, 8), 19: (7, 12), 20: (6, 12),
       21: (5, 12), 22: (4, 12), 23: (4, 10), 24: (4, 8)}


@triton.jit
def _history(state, mapping, prefix, rejected, reset_bits, priority, bs: tl.constexpr, tile: tl.constexpr):
    row = tl.arange(0, tile)
    live = row < bs
    idx = tl.load(mapping+row, live, 0).to(tl.int64)
    p = (tl.load(prefix+row, live, 0) - tl.load(rejected+row, live, 0)).to(tl.float32)
    s = state + idx*4
    seen = tl.where(((reset_bits >> row) & 1) != 0, 0., tl.load(s+2, live, 0.))
    c = p - tl.load(s, live, 0.)
    prev = tl.where(seen < .5, 5., tl.where(seen < 1.5, c, .5*(c+tl.load(s+1, live, 0.))))
    conf = tl.where(seen < .5, -3., tl.load(s+3, live, 0.))
    tl.store(s, p, live)
    tl.store(s+1, tl.where(seen < .5, 0., c), live)
    tl.store(s+2, tl.minimum(seen+1., 2.), live)
    tl.store(priority+row, prev/5.+conf/3., live)


@triton.jit
def _confidence(scores, mapping, state, stride0, stride1, stride2,
                k: tl.constexpr, depth: tl.constexpr, tile: tl.constexpr):
    b = tl.program_id(0)
    j = tl.arange(0, tile)
    parent = tl.full((), 0, tl.int32)
    score = tl.full((), 0., tl.float32)
    for d in tl.static_range(depth):
        v = tl.load(scores+b*stride0+d*stride1+parent*stride2+j, j < k, -float("inf")).to(tl.float32)
        top = tl.max(v, 0)
        score -= tl.log(tl.sum(tl.exp(v-top), 0))
        parent = tl.argmax(v, 0, tie_break_left=True)
    tl.store(state + tl.load(mapping+b).to(tl.int64)*4+3, score)


class History:
    def __init__(self, spec):
        self.state = torch.zeros((spec.max_num_reqs, 4), dtype=torch.float32, device=spec.device)
        self.owners = {}

    def begin(self, batch, rejected):
        owners = self.owners
        reset = 0
        for row, (slot, name) in enumerate(zip(batch.idx_mapping_np, batch.req_ids)):
            if owners.get(slot) != name or batch.num_computed_tokens_np[row] == 0:
                reset |= 1 << row
            owners[slot] = name
        self.mapping = batch.idx_mapping
        n = batch.num_reqs
        priority = self.state.new_empty(n)
        _history[(1,)](self.state, self.mapping, batch.seq_lens, rejected, reset, priority,
                        n, triton.next_power_of_2(n))
        return priority

    def finish(self, scores):
        _confidence[(scores.size(0),)](scores, self.mapping, self.state, *scores.stride()[:3],
                                       scores.size(-1), min(7, scores.size(1)),
                                       triton.next_power_of_2(scores.size(-1)))


@triton.jit
def _conv(x, delta, base, pos, out, dx, dr, dt, bt, hidden: tl.constexpr,
          group: tl.constexpr, taps: tl.constexpr, tile: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1) * tile + tl.arange(0, tile)
    j = tl.load(pos + r)
    acc = tl.full((tile,), 0, tl.float32)
    for t in tl.static_range(taps):
        valid = (c < hidden) & (j >= t)
        w = tl.load(base + t * bt + c, valid, 0).to(tl.float32)
        d = tl.load(delta + r * dr + t * dt + c // group, valid, 0).to(tl.float32)
        v = tl.load(x + (r-t)*dx + c, valid, 0).to(tl.float32)
        acc += (w + d) * v
    tl.store(out + r * hidden + c, acc, c < hidden)


def convolve(layer, x, delta, side, pos):
    base = layer.base_kernel[side]
    h = x.size(1)
    out = torch.empty((x.size(0), h), device=x.device, dtype=x.dtype)
    _conv[(x.size(0), triton.cdiv(h, 512))](
        x, delta, base, pos, out, x.stride(0), delta.stride(0), delta.stride(1),
        base.stride(0), h, layer.group_size, layer.taps, 512)
    return out


def layout(priority, dense_width):
    bs = priority.numel()
    long, medium = MIX[bs]
    rank = priority.argsort(descending=True, stable=True).argsort()
    lengths = torch.where(rank < long, 16, torch.where(rank < long+medium, 12, 8)).int()
    end = lengths.cumsum(0, dtype=torch.int32)
    cu = torch.nn.functional.pad(end, (1, 0))
    row = torch.arange(256, device=priority.device)
    owner = torch.searchsorted(end, row.int(), right=True)
    pos = row - cu[owner]
    head_row = torch.arange(256-bs, device=priority.device)
    head_owner = torch.searchsorted(end-torch.arange(1, bs+1, device=end.device),
                                    head_row, right=True)
    src = head_row + head_owner + 1
    dst = head_owner * 15 + pos[src] - 1
    return cu, lengths, pos, owner * dense_width + pos, src, dst


def candidates(spec, priority, metadata, slots):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import BatchDescriptor, set_forward_context
    bs, width = priority.numel(), spec.num_query_per_req
    cu, lengths, pos, rows, take, dst = layout(priority, width)
    positions = spec.input_buffers.positions[rows]
    inputs = spec.input_buffers.input_ids
    anchors = inputs[:bs*width:width]
    cache = {}
    mapped = {}
    packed_slots = {}
    for name, value in slots.items():
        key = value.data_ptr()
        if key not in cache:
            cache[key] = value[rows]
        packed_slots[name] = cache[key]
    by_identity = {}
    for name, m in metadata.items():
        if id(m) not in by_identity:
            end = torch.minimum(positions[cu[1:].long()-1] + 1,
                                torch.full_like(lengths, spec.max_model_len)).to(m.seq_lens.dtype)
            by_identity[id(m)] = replace(m, num_actual_tokens=256, max_query_len=16,
                                      query_start_loc=cu, seq_lens=end,
                                      block_table=m.block_table[:bs], slot_mapping=m.slot_mapping[rows],
                                      scheduler_metadata=None)
        mapped[name] = by_identity[id(m)]
    dm = spec.model.model
    def apply(layer, x, body):
        coeff = layer.kernel_projection(x).reshape(x.size(0), 2, layer.taps, layer.num_groups)
        x = convolve(layer, x, coeff[:, 0], 0, pos)
        return convolve(layer, body(x), coeff[:, 1], 1, pos)
    with set_forward_context(mapped, spec.vllm_config, num_tokens=256,
                             cudagraph_runtime_mode=CUDAGraphMode.NONE,
                             slot_mapping=packed_slots, batch_descriptor=BatchDescriptor(num_tokens=256),
                             is_padding=spec.input_buffers.is_padding[rows]):
        x = dm.embed_input_ids(inputs[rows])
        residual = None
        for layer in dm.layers:
            if residual is None:
                residual = x
                x = layer.input_layernorm(x)
            else:
                x, residual = layer.input_layernorm(x, residual)
            x = apply(layer.attention_conv, x, lambda h: layer.self_attn(positions=positions, hidden_states=h))
            x, residual = layer.post_attention_layernorm(x, residual)
            x = apply(layer.mlp_conv, x, layer.mlp)
        x, _ = dm.norm(x, residual)
    head = x[take]
    ids, unary = spec.model.compute_candidates(head)
    def scatter(t):
        out = t.new_zeros((bs*15, t.size(-1)))
        out.index_copy_(0, dst, t)
        return out.view(bs, 15, -1)
    ids = scatter(ids)
    return ids, dm.candidate_selector(ids, scatter(unary), scatter(head), anchors), lengths - 1
