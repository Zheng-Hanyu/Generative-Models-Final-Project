"""Wide WY and snapshot reference fixtures. Never imported by the live runner."""

import gdn_wy
import torch
import triton
import triton.language as tl
from mask import layout
from packed import PackedVerifier

_WY_64_WARPS = 4
_WIDE_REFINE_CTAS = 1152


@triton.jit
def preorder(
    parent, bits, order, N: tl.constexpr, P: tl.constexpr, WORDS: tl.constexpr
):
    i = tl.arange(0, P)
    valid = (i[:, None] < N) & (i[None, :] < N)
    words = tl.load(bits + i[:, None] * WORDS + i[None, :] // 32, valid, other=0)
    ancestor = ((words >> (i[None, :] & 31)) & 1) != 0
    size = tl.sum(ancestor.to(tl.int32), 0)
    p = tl.load(parent + i, i < N, other=-2).to(tl.int32)
    earlier_sibling = (p[:, None] == p[None, :]) & (i[:, None] > i[None, :])
    start = tl.sum(tl.where(earlier_sibling, size[None, :], 0), 1) + (i != 0).to(
        tl.int32
    )
    rank = tl.sum(tl.where(ancestor, start[None, :], 0), 1)
    tl.store(order + rank, i, i < N)


@triton.jit
def pack_subtrees(
    order,
    paths,
    depth,
    groups,
    leading,
    N: tl.constexpr,
    PATH: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUPS: tl.constexpr,
):
    # A contiguous DFS range needs only the ancestors of its first node added.
    # Fill each tile before moving to the next range to limit redundant work.
    i = tl.arange(0, WIDTH)
    start = 0
    for group in range(GROUPS):
        if start < N:
            first = tl.load(order + start)
            prefix = tl.load(depth + first).to(tl.int32)
            node = tl.load(
                order + start + i - prefix,
                (i >= prefix) & (start + i - prefix < N),
                other=-1,
            )
            ancestor = tl.load(paths + first * PATH + i, i < prefix, other=-1)
            tl.store(groups + group * WIDTH + i, tl.where(i < prefix, ancestor, node))
            tl.store(leading + group, prefix)
            start += WIDTH - prefix
        else:
            tl.store(leading + group, -1)


@triton.jit
def _conv(
    x,
    w,
    hist,
    slots,
    previous,
    window,
    out,
    D: tl.constexpr,
    W: tl.constexpr,
    SX: tl.constexpr,
    SW: tl.constexpr,
    SH: tl.constexpr,
    SD: tl.constexpr,
    ST: tl.constexpr,
    BLOCK: tl.constexpr,
    uncertain=None,
    N: tl.constexpr = 0,
    SLOT_STRIDE: tl.constexpr = 0,
):
    if N:
        req = tl.program_id(2)
        row = req * N
        x += row * SX
        slots += req * SLOT_STRIDE
        previous += req
        window += row * W
        out += row * D
        uncertain += req
    node = tl.program_id(0)
    if uncertain is not None and node == 0 and tl.program_id(1) == 0:
        tl.store(uncertain, 0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(slots).to(tl.int64)
    offset = tl.load(previous) - 1
    acc = tl.full((BLOCK,), 0, tl.float32)
    for j in tl.static_range(W):
        row = tl.load(window + node * W + j)
        val = tl.load(x + row * SX + col, mask=(row >= 0) & (col < D), other=0)
        old = tl.load(
            hist + slot * SH + col * SD + (offset + W - 1 + row) * ST,
            mask=(row < 0) & (col < D),
            other=0,
        )
        weight = tl.load(w + col * SW + j, mask=col < D, other=0)
        acc += tl.where(row >= 0, val, old) * weight
    tl.store(out + node * D + col, acc / (1 + tl.exp(-acc)), mask=col < D)


@triton.jit
def _recur(
    x,
    a,
    b,
    A,
    dt,
    parents,
    slots,
    previous,
    state,
    out,
    N: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    D: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    SS: tl.constexpr,
    BV: tl.constexpr,
):
    # Parent-indexed extension of vLLM's fused_sigmoid_gating_delta_rule_update
    # (Apache-2.0). One CTA owns its state tile throughout the topological walk.
    head = tl.program_id(0)
    vk = tl.arange(0, K)
    vv = tl.program_id(1) * BV + tl.arange(0, BV)
    tile = head * V * K + vv[:, None] * K + vk[None, :]
    qh = head // (HV // H)
    decay = -tl.exp(tl.load(A + head).to(tl.float32))
    bias = tl.load(dt + head).to(tl.float32)
    old_slot = tl.load(slots + tl.load(previous) - 1)
    for node in range(N):
        parent = tl.load(parents + node)
        src = tl.load(slots + tl.maximum(parent, 0))
        src = tl.where(node == 0, old_slot, src).to(tl.int64)
        mat = tl.load(state + src * SS + tile).to(tl.float32)
        q = tl.load(x + node * D + qh * K + vk).to(tl.float32)
        key = tl.load(x + node * D + H * K + qh * K + vk).to(tl.float32)
        val = tl.load(x + node * D + 2 * H * K + head * V + vv).to(tl.float32)
        q *= tl.rsqrt(tl.sum(q * q, 0) + 1.0e-6)
        q *= K**-0.5
        key *= tl.rsqrt(tl.sum(key * key, 0) + 1.0e-6)
        z = tl.load(a + node * SA + head).to(tl.float32) + bias
        mat *= tl.exp(decay * tl.where(z <= 20.0, tl.log(1.0 + tl.exp(z)), z))
        beta = tl.sigmoid(tl.load(b + node * SB + head).to(tl.float32))
        # Match the SM100 vLLM 0.34 GDN reduction: the last four value rows
        # in a 32-row tile contract the first product of each pair into an FMA.
        # Even one ULP in this prediction can persist in the recurrent state.
        lo, hi = tl.split(tl.permute(tl.reshape(mat, (BV, K // 4, 2, 2)), (0, 1, 3, 2)))
        kl, kh = tl.split(tl.permute(tl.reshape(key, (K // 4, 2, 2)), (0, 2, 1)))
        pairs = tl.fma(lo, kl[None, :, :], hi * kh[None, :, :])
        tail_prediction = tl.sum(tl.sum(pairs, 2), 1)
        prediction = tl.where(
            vv % 32 >= 28, tail_prediction, tl.sum(mat * key[None, :], 1)
        )
        update = (val - prediction) * beta
        mat += update[:, None] * key[None, :]
        tl.store(out + (node * HV + head) * V + vv, tl.sum(mat * q[None, :], 1))
        dest = tl.load(slots + node).to(tl.int64)
        tl.store(state + dest * SS + tile, mat)
        tl.debug_barrier()


class ReferenceVerifier(PackedVerifier):
    def __init__(self, *, snapshot=False):
        super().__init__()
        self.snapshot_states = snapshot

    def begin_request(self, n, prefix, tree, batch_plan=None, *, defer_layout=False):
        self.tree = tree
        self.n = n
        self.prefix = prefix
        self.parent = tree.parents[0, :n].contiguous()
        depth = tree.depths[0, :n]
        self.words = triton.next_power_of_2(triton.cdiv(n, 32))
        self.max_path = min(self.max_depth + 1, n)
        self.layout_key = n, self.max_path, self.snapshot_states
        plan = (
            batch_plan if batch_plan is not None else self.layouts.get(self.layout_key)
        )
        if plan is None:
            stable_depth = torch.empty_like(depth)
            bits = torch.empty((n, self.words), device=depth.device, dtype=torch.int32)
            window = torch.empty((n, 4), device=depth.device, dtype=torch.int64)
            paths = torch.empty(
                (n, self.max_path), device=depth.device, dtype=torch.int32
            )
            groups = leading = order = None
            num_groups = 1
            if not self.snapshot_states and n > 32:
                order = paths.new_empty(n)
                num_groups = triton.cdiv(n, 33 - self.max_path)
                groups = order.new_empty((num_groups, 32))
                leading = order.new_empty(num_groups)
            plan = stable_depth, bits, window, paths, groups, leading, order, num_groups
            self.layouts[self.layout_key] = plan
        (
            self.depth,
            self.bits,
            self.window,
            self.paths,
            self.groups,
            self.leading,
            order,
            self.num_groups,
        ) = plan
        if not defer_layout:
            layout[(1,)](
                self.parent,
                depth,
                self.depth,
                self.bits,
                self.window,
                self.paths,
                n,
                triton.next_power_of_2(n),
                self.words,
                self.max_path,
                LEAF_OUTPUTS=n <= 32 and not self.snapshot_states,
            )
        if order is not None:
            preorder[(1,)](
                self.parent, self.bits, order, n, triton.next_power_of_2(n), self.words
            )
            pack_subtrees[(1,)](
                order,
                self.paths,
                self.depth,
                self.groups,
                self.leading,
                n,
                self.max_path,
                32,
                self.num_groups,
            )
        self.queue = self.uncertain = self.refine_qk = self.damping = self.gates = None
        if not self.snapshot_states and batch_plan is None:
            scratch = self.gdn_scratch.get(self.layout_key)
            if scratch is None:
                gates = depth.new_empty((n, 2, 48), dtype=torch.float32)
                refine_qk = gates.new_empty((n, 2 * 16 * 128))
                queue = uncertain = damping = None
                if n > 32:
                    damping = gates.new_empty((n, self.max_path, 48))
                    queue = self.paths.new_empty(n * 48 * 128)
                    uncertain = self.paths.new_empty(1)
                scratch = queue, uncertain, refine_qk, damping, gates
                self.gdn_scratch[self.layout_key] = scratch
            self.queue, self.uncertain, self.refine_qk, self.damping, self.gates = (
                scratch
            )
        self.layers = []
        self.active = True
        self.attention_index = None

    def gdn(
        self,
        layer,
        mixed_qkv,
        b,
        a,
        core_attn_out,
        state_slots=None,
        batch_buffers=None,
        requests=(),
    ):
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        slots, previous = state_slots or self.graph_slots or self.state_slots(layer)
        conv, state = layer.kv_cache
        if not is_conv_state_dim_first():
            conv = conv.transpose(-1, -2)
        w = layer.conv1d.weight.squeeze(1)
        assert w.shape[1] == 4 and layer.conv1d.bias is None and state.stride(-1) == 1
        n, d = self.n, mixed_qkv.shape[-1]
        if batch_buffers is None:
            depth, bits, window, paths = self.depth, self.bits, self.window, self.paths
            queue, uncertain, qk = self.queue, self.uncertain, self.refine_qk
            damping, gates = self.damping, self.gates
            batch_size, stride, batch_width = 1, 0, 0
        else:
            depth, bits, window, paths, qk, gates = batch_buffers
            queue = uncertain = damping = None
            batch_size, stride, batch_width = len(requests), slots.stride(0), n
        x = torch.empty((batch_size * n, d), device=a.device, dtype=mixed_qkv.dtype)
        hv = layer.num_v_heads
        h = layer.num_k_heads
        k, v = layer.head_k_dim, layer.head_v_dim
        assert (h, hv, k, v) == (16, 48, 128, 128)
        assert (
            state.stride(-2) == k and state.stride(-3) == v * k and layer.tp_size == 1
        )
        exact = n <= 32 and not self.snapshot_states
        if exact:
            gdn_wy.prepare_small_tree[(n, d // 512, batch_size)](
                mixed_qkv,
                w,
                conv,
                slots,
                previous,
                window,
                x,
                qk,
                a,
                b,
                layer.A_log,
                layer.dt_bias,
                gates,
                a.stride(0),
                b.stride(0),
                d,
                mixed_qkv.stride(0),
                w.stride(0),
                *conv.stride(),
                batch_width,
                stride,
            )
        else:
            _conv[(n, triton.cdiv(d, 256), batch_size)](
                mixed_qkv,
                w,
                conv,
                slots,
                previous,
                window,
                x,
                d,
                4,
                mixed_qkv.stride(0),
                w.stride(0),
                *conv.stride(),
                256,
                uncertain,
                batch_width,
                stride,
            )
        if self.snapshot_states:
            _recur[(hv, v // 16)](
                x,
                a,
                b,
                layer.A_log,
                layer.dt_bias,
                self.parent,
                slots,
                previous,
                state,
                core_attn_out,
                n,
                h,
                hv,
                k,
                v,
                d,
                a.stride(0),
                b.stride(0),
                state.stride(0),
                16,
            )
            self.layers.append(("gdn", state, slots, conv, mixed_qkv, previous))
            return

        if exact:
            cols = 16
            gdn_wy.verify_leaves[(n, hv * v // cols, batch_size)](
                x,
                qk,
                gates,
                paths,
                depth,
                bits,
                slots,
                previous,
                state,
                core_attn_out,
                self.max_path,
                h,
                hv,
                k,
                v,
                d,
                state.stride(0),
                cols,
                n,
                stride,
                enable_fp_fusion=False,
            )
        else:
            gdn_wy.prepare[(n, h // 2 + hv // 8, batch_size)](
                x,
                a,
                b,
                layer.A_log,
                layer.dt_bias,
                paths,
                depth,
                qk,
                damping,
                gates,
                h,
                hv,
                k,
                d,
                a.stride(0),
                b.stride(0),
                self.max_path,
                triton.next_power_of_2(self.max_path),
                N=batch_width,
                enable_fp_fusion=False,
            )
            bv, warps = (32, 4) if n <= 16 else (64, 8)
            if n == 64:
                # Three or four DFS tiles hit a different occupancy tradeoff here.
                warps = _WY_64_WARPS
            block = min(32, max(16, triton.next_power_of_2(n)))
            gdn_wy.verify[(hv, v // bv, self.num_groups * batch_size)](
                x,
                gates,
                bits,
                slots,
                previous,
                state,
                core_attn_out,
                self.groups,
                self.leading,
                queue,
                uncertain,
                damping,
                depth,
                self.max_path,
                n,
                block,
                self.words,
                self.max_path - 1,
                h,
                hv,
                k,
                v,
                d,
                state.stride(0),
                bv,
                self.groups is not None,
                True,
                SLOT_STRIDE=stride,
                num_warps=warps,
                num_stages=1,
            )
            if uncertain is not None:
                # More resident CTAs reduce the work each one drains from the
                # larger sparse rounding queue. The recurrence layout is unchanged.
                refine_ctas = _WIDE_REFINE_CTAS if n in (64, 128) else min(768, 16 * n)
                gdn_wy.refine[(refine_ctas, batch_size)](
                    x,
                    qk,
                    gates,
                    paths,
                    depth,
                    slots,
                    previous,
                    state,
                    core_attn_out,
                    queue,
                    uncertain,
                    self.max_path,
                    h,
                    hv,
                    k,
                    v,
                    d,
                    state.stride(0),
                    N=batch_width,
                    SLOT_STRIDE=stride,
                    enable_fp_fusion=False,
                )
        shape = (h, hv, k, v, d, a.stride(0), b.stride(0), state.stride(0))
        if requests:
            for row, (tokens, child) in enumerate(requests):
                child.gdn_shape = shape
                child.layers.append(
                    (
                        "gdn",
                        state,
                        slots[row],
                        conv,
                        mixed_qkv[tokens],
                        previous[row : row + 1],
                        x[tokens],
                        a[tokens],
                        b[tokens],
                        layer.A_log,
                        layer.dt_bias,
                    )
                )
        else:
            self.gdn_shape = shape
            self.layers.append(
                (
                    "gdn",
                    state,
                    slots,
                    conv,
                    mixed_qkv,
                    previous,
                    x,
                    a,
                    b,
                    layer.A_log,
                    layer.dt_bias,
                )
            )
