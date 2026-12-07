# SPDX-License-Identifier: Apache-2.0
"""SpecPilot tree-WY for the Qwen3.8 GDN layout used by vLLM on SM100.

For strict ancestors s of t, X[t,s] = beta[t] exp(gamma[t]-gamma[s]) k[t]·k[s].
The update coefficients solve (I+X)u = beta(v - exp(gamma) K h0).
Since X is nilpotent, the solve uses the factors (I-X)(I+X²)(I+X⁴)...
Verification reads h0 and emits node activations. Cache commit replays the selected
path with the sequential vLLM reduction from the original state.
"""

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@triton.jit
def _solve(X, rhs, DEPTH: tl.constexpr):
    # Highest power needed is bounded by actual permitted tree depth.
    if DEPTH >= 2:
        X2 = tl.dot(X, X, input_precision="tf32x3")
        if DEPTH >= 4:
            X4 = tl.dot(X2, X2, input_precision="tf32x3")
            if DEPTH >= 8:
                X8 = tl.dot(X4, X4, input_precision="tf32x3")
                if DEPTH >= 16:
                    X16 = tl.dot(X8, X8, input_precision="tf32x3")
                    rhs = tl.dot(X16, rhs, rhs, input_precision="tf32x3")
                rhs = tl.dot(X8, rhs, rhs, input_precision="tf32x3")
            rhs = tl.dot(X4, rhs, rhs, input_precision="tf32x3")
        rhs = tl.dot(X2, rhs, rhs, input_precision="tf32x3")
    return rhs - tl.dot(X, rhs, input_precision="tf32x3")


@triton.jit
def verify(
    x,
    gates,
    bits,
    slots,
    previous,
    state,
    out,
    groups,
    leading,
    queue,
    count,
    damping,
    depth,
    STEPS: tl.constexpr,
    N: tl.constexpr,
    P: tl.constexpr,
    WORDS: tl.constexpr,
    DEPTH: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    D: tl.constexpr,
    SS: tl.constexpr,
    BV: tl.constexpr,
    GROUPED: tl.constexpr,
    GUARD: tl.constexpr,
    SLOT_STRIDE: tl.constexpr = 0,
):
    """Adapted from SpecPilot's _gdn_tree_wy_kernel at 1058dc2."""
    if SLOT_STRIDE:
        req = tl.program_id(2)
        row = req * N
        x += row * D
        gates += row * 2 * HV
        bits += row * WORDS
        slots += req * SLOT_STRIDE
        previous += req
        out += row * HV * V
        queue += row * HV * V
        count += req
        damping += row * STEPS * HV
        depth += row
    head = tl.program_id(0)
    qh = head // (HV // H)
    vv = tl.program_id(1) * BV + tl.arange(0, BV)
    kk = tl.arange(0, K)
    t = tl.arange(0, P)
    if GROUPED:
        group = tl.program_id(2)
        prefix = tl.load(leading + group)
        if prefix < 0:
            return
        node = tl.load(groups + group * P + t)
        valid = node >= 0
        write = valid & (t >= prefix)
    else:
        node = t
        valid = node < N
        write = valid
    parent_bit = tl.load(
        bits + node[:, None] * WORDS + (node[None, :] // 32),
        valid[:, None] & valid[None, :],
        other=0,
    )
    incl = ((parent_bit >> (node[None, :] & 31)) & 1) != 0
    strict = incl & (t[:, None] != t[None, :])
    base = x + node[:, None] * D + qh * K + kk[None, :]
    q = tl.load(base, valid[:, None], other=0)
    k = tl.load(base + H * K, valid[:, None], other=0)
    v = tl.load(
        x + node[:, None] * D + 2 * H * K + head * V + vv[None, :],
        valid[:, None],
        other=0,
    ).to(tl.float32)
    beta = tl.load(gates + node * 2 * HV + HV + head, valid, other=0)
    rq = tl.rsqrt(tl.sum(q.to(tl.float32) * q.to(tl.float32), 1) + 1.0e-6) * K**-0.5
    rk = tl.rsqrt(tl.sum(k.to(tl.float32) * k.to(tl.float32), 1) + 1.0e-6)
    slot = tl.load(slots + tl.load(previous) - 1).to(tl.int64)
    h0 = tl.load(state + slot * SS + head * V * K + vv[None, :] * K + kk[:, None])
    hi = h0.to(tl.bfloat16)
    rem = h0 - hi.to(tl.float32)
    mid = rem.to(tl.bfloat16)
    low = (rem - mid.to(tl.float32)).to(tl.bfloat16)
    kh = tl.dot(k, hi) + tl.dot(k, mid) + tl.dot(k, low)
    qh0 = tl.dot(q, hi) + tl.dot(q, mid) + tl.dot(q, low)
    kt = tl.trans(k)
    kkt = tl.dot(k, kt) * (rk[:, None] * rk[None, :])
    qkt = tl.dot(q, kt) * (rq[:, None] * rk[None, :])
    earlier = tl.load(depth + node, valid, other=0).to(tl.int32) + 1
    weight = tl.load(
        damping + ((node[:, None] * STEPS + earlier[None, :]) * HV + head),
        strict,
        other=0.0,
    )
    X = (beta[:, None] * weight) * kkt
    weight += (t[:, None] == t[None, :]).to(tl.float32)
    Q = weight * qkt
    decay_prod = tl.load(damping + node * STEPS * HV + head, valid, other=0.0)
    rhs = beta[:, None] * (v - (decay_prod * rk)[:, None] * kh)
    u = _solve(X, rhs, DEPTH)
    if DEPTH >= 8:
        # Long paths can make the intermediate powers much larger than the
        # solution. Reusing the factorization on the residual controls the
        # cancellation without changing the tree-WY formulation.
        residual = rhs - tl.dot(X, u, u, input_precision="tf32x3")
        u += _solve(X, residual, DEPTH)
    base_out = (decay_prod * rq)[:, None] * qh0
    output = tl.dot(Q, u, base_out, input_precision="tf32x3")
    position = (node[:, None] * HV + head) * V + vv[None, :]
    tl.store(out + position, output, write[:, None])
    if GUARD:
        # Recompute values whose rounding is sensitive to the tree-WY
        # reduction order. The absolute term covers cancellation near zero.
        bits32 = tl.abs(output).to(tl.uint32, bitcast=True)
        ulp = (bits32 & 0x7F800000).to(tl.float32, bitcast=True) * 2**-23
        distance = tl.abs((bits32 & 0xFFFF).to(tl.int32) - 32768) * ulp
        initial_norm = tl.sqrt(tl.sum(h0 * h0, 0))
        update_norm = tl.dot(
            weight.to(tl.bfloat16),
            tl.abs(u).to(tl.bfloat16),
        )
        # Bound the scale of both contributions before cancellation. Using
        # the magnitude of the final output alone misses small residuals.
        scale = (decay_prod[:, None] * initial_norm[None, :] + update_norm) * K**-0.5
        tolerance = scale * 2.5e-6
        uncertain = ((distance <= tolerance) & write[:, None]).reshape(P * BV)
        size = tl.sum(uncertain.to(tl.int32), 0)
        if size > 0:
            start = tl.atomic_add(count, size, sem="relaxed")
            rank = tl.cumsum(uncertain.to(tl.int32), 0) - 1
            tl.store(queue + start + rank, position.reshape(P * BV), uncertain)


@gluon.jit
def replay(
    ptrs,
    path,
    count,
    H: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    D: gl.constexpr,
    SA: gl.constexpr,
    SB: gl.constexpr,
    SS: gl.constexpr,
    BV: gl.constexpr,
    DT_FP32: gl.constexpr = True,
    LAYERS: gl.constexpr = 0,
    PATH: gl.constexpr = 0,
    PREPARED: gl.constexpr = False,
):
    if LAYERS:
        req = gl.program_id(0) // LAYERS
        path += req * PATH
        count += req
    # Fix the SM100 reduction layout used by the snapshot control. In
    # particular, keep four adjacent K elements in each lane's registers.
    mat_layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
    key_layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    layer = gl.program_id(0)
    head = gl.program_id(1)
    vv = gl.program_id(2) * BV + gl.arange(0, BV, layout=gl.SliceLayout(1, mat_layout))
    kk_mat = gl.arange(0, K, layout=gl.SliceLayout(0, mat_layout))
    kk = gl.arange(0, K, layout=key_layout)
    table = ptrs + layer * (12 if PREPARED else 10)
    state = gl.load(table).to(gl.pointer_type(gl.float32))
    slots = gl.load(table + 1).to(gl.pointer_type(gl.int32))
    previous = gl.load(table + 4).to(gl.pointer_type(gl.int32))
    x = gl.load(table + 5).to(gl.pointer_type(gl.bfloat16))
    a = gl.load(table + 6).to(gl.pointer_type(gl.bfloat16))
    b = gl.load(table + 7).to(gl.pointer_type(gl.bfloat16))
    A = gl.load(table + 8).to(gl.pointer_type(gl.float32))
    dtype: gl.constexpr = gl.float32 if DT_FP32 else gl.bfloat16
    dt = gl.load(table + 9).to(gl.pointer_type(dtype))
    if PREPARED:
        normalized = gl.load(table + 10).to(gl.pointer_type(gl.float32))
        gates = gl.load(table + 11).to(gl.pointer_type(gl.float32))
    slot = gl.load(slots + gl.load(previous) - 1).to(gl.int64)
    tile = head * V * K + vv[:, None] * K + kk_mat[None, :]
    mat = gl.load(state + slot * SS + tile)
    decay = -gl.exp(gl.load(A + head))
    bias = gl.load(dt + head).to(gl.float32)
    qh = head // (HV // H)
    steps = gl.load(count)
    if PREPARED:
        for i in range(steps):
            node = gl.load(path + i)
            key = gl.load(normalized + node*2*H*K + H*K + qh*K + kk_mat)
            val = gl.load(x + node*D + 2*H*K + head*V + vv).to(gl.float32)
            mat *= gl.load(gates + node*2*HV + head)
            beta = gl.load(gates + node*2*HV + HV + head)
            pred = gl.sum(mat * key[None, :], 1)
            mat = gl.fma(((val-pred)*beta)[:, None], key[None, :], mat)
        dest = gl.load(slots + steps - 1).to(gl.int64)
        gl.store(state + dest * SS + tile, mat)
        return
    for i in range(steps):
        node = gl.load(path + i)
        key = gl.load(x + node * D + H * K + qh * K + kk).to(gl.float32)
        key *= gl.rsqrt(gl.sum(key * key, 0) + 1.0e-6)
        key = gl.convert_layout(key, gl.SliceLayout(0, mat_layout))
        val = gl.load(x + node * D + 2 * H * K + head * V + vv).to(gl.float32)
        z = gl.load(a + node * SA + head).to(gl.float32) + bias
        g = decay * gl.where(z <= 20.0, gl.log(1.0 + gl.exp(z)), z)
        beta = 1.0 / (1.0 + gl.exp(-gl.load(b + node * SB + head).to(gl.float32)))
        mat *= gl.exp(g)
        tail_layout: gl.constexpr = gl.BlockedLayout(
            [1, 1, 2], [1, 32, 1], [4, 1, 1], [2, 1, 0]
        )
        tail_pairs = gl.convert_layout(
            gl.permute(gl.reshape(mat, (BV, K // 4, 2, 2)), (0, 1, 3, 2)),
            gl.BlockedLayout([1, 1, 2, 2], [1, 32, 1, 1], [4, 1, 1, 1], [3, 2, 1, 0]),
        )
        lo, hi = gl.split(tail_pairs)
        lo = gl.convert_layout(lo, tail_layout)
        hi = gl.convert_layout(hi, tail_layout)
        kl, kh = gl.split(
            gl.convert_layout(
                gl.permute(gl.reshape(key, (K // 4, 2, 2)), (0, 2, 1)),
                gl.BlockedLayout([1, 2, 2], [32, 1, 1], [1, 1, 4], [2, 1, 0]),
            )
        )
        kl = gl.convert_layout(kl, gl.SliceLayout(0, tail_layout))
        kh = gl.convert_layout(kh, gl.SliceLayout(0, tail_layout))
        pairs = gl.fma(lo, kl[None, :, :], hi * kh[None, :, :])
        tail = gl.convert_layout(
            gl.sum(gl.sum(pairs, 2), 1), gl.SliceLayout(1, mat_layout)
        )
        pred = gl.where(vv % 32 >= 28, tail, gl.sum(mat * key[None, :], 1))
        mat = gl.fma((val - pred)[:, None] * beta, key[None, :], mat)
    dest = gl.load(slots + steps - 1).to(gl.int64)
    gl.store(state + dest * SS + tile, mat)


@gluon.jit
def _normalize_in_warp(x, C: gl.constexpr, K: gl.constexpr):
    # Match the 32-lane reduction followed by the four-way warp reduction
    # in the FP32 Triton GDN kernel.
    square = gl.reshape(x * x, (C, K // 32, 32))
    norm = gl.sum(gl.sum(square, 2), 1)
    return (
        x
        * gl.convert_layout(gl.rsqrt(norm + 1.0e-6), gl.SliceLayout(1, x.type.layout))[
            :, None
        ]
    )


@gluon.jit
def _multiply(a, b):
    return a * b


@gluon.jit
def prepare(
    x,
    a,
    b,
    A,
    dt,
    paths,
    depth,
    qk,
    damping,
    gates,
    H: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    D: gl.constexpr,
    SA: gl.constexpr,
    SB: gl.constexpr,
    STEPS: gl.constexpr,
    P: gl.constexpr,
    N: gl.constexpr = 0,
):
    if N:
        row = gl.program_id(2) * N
        x += row * D
        a += row * SA
        b += row * SB
        paths += row * STEPS
        depth += row
        qk += row * 2 * H * K
        damping += row * STEPS * HV
        gates += row * 2 * HV
    node = gl.program_id(0)
    task = gl.program_id(1)
    if task < H // 2:
        # Each warp handles one query or key head, with the reference norm
        # reduction order preserved for the exact BF16 refinement.
        qk_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
        qk_head = task * 4 + gl.arange(0, 4, layout=gl.SliceLayout(1, qk_layout))
        kk = gl.arange(0, K, layout=gl.SliceLayout(0, qk_layout))
        offset = qk_head[:, None] * K + kk[None, :]
        value = gl.load(x + node * D + offset).to(gl.float32)
        value = _normalize_in_warp(value, 4, K)
        value = gl.where(qk_head[:, None] < H, value * K**-0.5, value)
        gl.store(qk + node * 2 * H * K + offset, value)
    else:
        # Store products from an ancestor to its descendants directly.
        # Subtracting two full-prefix log sums loses small local decays.
        gate_layout: gl.constexpr = gl.BlockedLayout([1, 1], [4, 8], [4, 1], [1, 0])
        gate_head = (task - H // 2) * 8 + gl.arange(
            0, 8, layout=gl.SliceLayout(0, gate_layout)
        )
        d = gl.arange(0, P, layout=gl.SliceLayout(1, gate_layout))
        last = gl.load(depth + node)
        valid = d <= last
        p = gl.load(paths + node * STEPS + d, valid, other=0)
        a_in = gl.load(
            a + p[:, None] * SA + gate_head[None, :], valid[:, None], other=0
        )
        decay = -gl.exp(gl.load(A + gate_head).to(gl.float32))
        bias = gl.load(dt + gate_head).to(gl.float32)
        z = a_in.to(gl.float32) + bias[None, :]
        g = gl.exp(decay[None, :] * gl.where(z <= 20.0, gl.log(1.0 + gl.exp(z)), z))
        prod = gl.associative_scan(
            gl.where(valid[:, None], g, 1.0), 0, _multiply, reverse=True
        )
        gl.store(
            damping + (node * STEPS + d[:, None]) * HV + gate_head[None, :],
            prod,
            d[:, None] < STEPS,
        )
        beta = 1.0 / (1.0 + gl.exp(-gl.load(b + node * SB + gate_head).to(gl.float32)))
        gl.store(
            gates + node * 2 * HV + gate_head[None, :] + d[:, None] * 0,
            g,
            d[:, None] == last,
        )
        gl.store(gates + node * 2 * HV + HV + gate_head, beta)


@gluon.jit
def _native_prediction(
    decayed, key, vcol, C: gl.constexpr, K: gl.constexpr, rows: gl.constexpr
):
    # Match the stock decoder's contracted reduction in the last four
    # V rows of each 32-row tile.
    shape: gl.constexpr = (C, K // 4, 2, 2)
    pair_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 2, 2], [1, 32, 1, 1], [4, 1, 1, 1], [3, 2, 1, 0]
    )
    ml, mh = gl.split(
        gl.convert_layout(
            gl.permute(gl.reshape(decayed, shape), (0, 1, 3, 2)), pair_layout
        )
    )
    kl, kh = gl.split(
        gl.convert_layout(
            gl.permute(gl.reshape(key, (key.shape[0], K // 4, 2, 2)), (0, 1, 3, 2)),
            pair_layout,
        )
    )
    high = mh * kh
    tail = gl.convert_layout(
        vcol % 32 >= 28, gl.SliceLayout(1, gl.SliceLayout(2, ml.type.layout))
    )
    pair = gl.where(tail[:, None, None], gl.fma(ml, kl, high), ml * kl + high)
    return gl.convert_layout(gl.sum(gl.sum(pair, 2), 1), rows)


@gluon.jit
def refine(
    x,
    qk,
    gates,
    paths,
    depth,
    slots,
    previous,
    state,
    out,
    queue,
    count,
    PATH: gl.constexpr,
    H: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    D: gl.constexpr,
    SS: gl.constexpr,
    C: gl.constexpr = 4,
    N: gl.constexpr = 0,
    SLOT_STRIDE: gl.constexpr = 0,
):
    """Resolve the small set of values near a BF16 rounding boundary."""
    if N:
        req = gl.program_id(1)
        row = req * N
        x += row * D
        qk += row * 2 * H * K
        gates += row * 2 * HV
        paths += row * PATH
        depth += row
        slots += req * SLOT_STRIDE
        previous += req
        out += row * HV * V
        queue += row * HV * V
        count += req
    matrix: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
    rows: gl.constexpr = gl.SliceLayout(1, matrix)
    kk = gl.arange(0, K, layout=gl.SliceLayout(0, matrix))
    first = gl.program_id(0) * C
    length = gl.load(count)
    slot = gl.load(slots + gl.load(previous) - 1).to(gl.int64)
    for start in range(first, length, gl.num_programs(0) * C):
        idx = start + gl.arange(0, C, layout=rows)
        valid = idx < length
        pos = gl.load(queue + idx, valid, other=0)
        node, head, vcol = pos // (HV * V), pos // V % HV, pos % V
        qhead = head // (HV // H)
        steps = gl.load(depth + node, valid, other=-1).to(gl.int32) + 1
        mat = gl.load(
            state + slot * SS + (head * V + vcol)[:, None] * K + kk[None, :],
            valid[:, None],
            other=0,
        )
        q = gl.load(qk + (node * 2 * H + qhead)[:, None] * K + kk[None, :])
        for step in range(gl.max(steps, 0)):
            active = step < steps
            ancestor = gl.load(paths + node * PATH + step, active, other=0)
            key = gl.load(
                qk + (ancestor * 2 * H + H + qhead)[:, None] * K + kk[None, :]
            )
            val = gl.load(x + ancestor * D + 2 * H * K + head * V + vcol).to(gl.float32)
            exp_g = gl.load(gates + ancestor * 2 * HV + head)
            beta = gl.load(gates + ancestor * 2 * HV + HV + head)
            decayed = mat * exp_g[:, None]
            prediction = _native_prediction(decayed, key, vcol, C, K, rows)
            update = (val - prediction) * beta
            mat = gl.where(active[:, None], gl.fma(update[:, None], key, decayed), mat)
        value = gl.sum(mat * q, 1)
        gl.store(out + pos, value, valid)


@gluon.jit
def prepare_small_tree(
    x,
    w,
    hist,
    slots,
    previous,
    window,
    out,
    qk,
    a,
    b,
    A,
    dt,
    gates,
    SA: gl.constexpr,
    SB: gl.constexpr,
    D: gl.constexpr,
    SX: gl.constexpr,
    SW: gl.constexpr,
    SH: gl.constexpr,
    SD: gl.constexpr,
    ST: gl.constexpr,
    N: gl.constexpr,
    SLOT_STRIDE: gl.constexpr,
    Offsets=None,
):
    """Convolve once, normalize the rounded BF16 Q/K, and prepare native gates."""
    node = gl.program_id(0)
    block = gl.program_id(1)
    req = gl.program_id(2)
    start = req * N
    if Offsets is not None:
        start = gl.load(Offsets + req)
        if start + node >= gl.load(Offsets + req + 1):
            return
    row = start + node
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    head = block * 4 + gl.arange(0, 4, layout=gl.SliceLayout(1, layout))
    k = gl.arange(0, 128, layout=gl.SliceLayout(0, layout))
    col = head[:, None] * 128 + k[None, :]
    slot = gl.load(slots + req * SLOT_STRIDE).to(gl.int64)
    offset = gl.load(previous + req) - 1
    acc = gl.full((4, 128), 0, gl.float32, layout=layout)
    for j in gl.static_range(4):
        idx = gl.load(window + row * 4 + j)
        val = gl.load(x + (start + idx) * SX + col, idx >= 0, other=0)
        old = gl.load(
            hist + slot * SH + col * SD + (offset + 3 + idx) * ST, idx < 0, other=0
        )
        weight = gl.load(w + col * SW + j)
        acc += gl.where(idx >= 0, val, old) * weight
    y = (acc / (1 + gl.exp(-acc))).to(gl.bfloat16)
    gl.store(out + row * D + col, y)
    if block < 8:
        value = _normalize_in_warp(y.to(gl.float32), 4, 128)
        value = gl.where(head[:, None] < 16, value * 128**-0.5, value)
        gl.store(qk + row * 4096 + col, value)
    elif block == 8:
        gate = gl.arange(0, 64, layout=gl.BlockedLayout([1], [32], [4], [0]))
        valid = gate < 48
        z = gl.load(a + row * SA + gate, valid, other=0).to(gl.float32) + gl.load(
            dt + gate, valid, other=0
        ).to(gl.float32)
        decay = -gl.exp(gl.load(A + gate, valid, other=0))
        g = gl.exp(decay * gl.where(z <= 20.0, gl.log(1.0 + gl.exp(z)), z))
        beta = 1.0 / (
            1.0 + gl.exp(-gl.load(b + row * SB + gate, valid, other=0).to(gl.float32))
        )
        gl.store(gates + row * 96 + gate, g, valid)
        gl.store(gates + row * 96 + 48 + gate, beta, valid)


@gluon.jit
def verify_leaves(
    x,
    qk,
    gates,
    paths,
    depth,
    owners,
    slots,
    previous,
    state,
    out,
    PATH: gl.constexpr,
    H: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    D: gl.constexpr,
    SS: gl.constexpr,
    C: gl.constexpr,
    N: gl.constexpr,
    SLOT_STRIDE: gl.constexpr,
):
    """Follow a leaf in native FP32 order and emit only its assigned nodes."""
    node = gl.program_id(0)
    tile = gl.program_id(1)
    req = gl.program_id(2)
    row = req * N
    if N > 32:
        owned = gl.load(owners + row + node).to(gl.uint64)
    else:
        owned = gl.load(owners + row + node).to(gl.uint32)
    if owned == 0:
        return
    head = tile // (V // C)
    qhead = head // (HV // H)
    slot = gl.load(slots + req * SLOT_STRIDE + gl.load(previous + req) - 1).to(gl.int64)
    matrix: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
    rows: gl.constexpr = gl.SliceLayout(1, matrix)
    kk = gl.arange(0, K, layout=gl.SliceLayout(0, matrix))
    vcol = (tile % (V // C)) * C + gl.arange(0, C, layout=rows)
    mat = gl.load(state + slot * SS + (head * V + vcol)[:, None] * K + kk[None, :])
    steps = gl.load(depth + row + node) + 1
    for step in range(steps):
        anc = row + gl.load(paths + (row + node) * PATH + step)
        key = gl.load(qk + (anc * 2 * H + H + qhead) * K + kk)
        val = gl.load(x + anc * D + 2 * H * K + head * V + vcol).to(gl.float32)
        exp_g = gl.load(gates + anc * 2 * HV + head)
        beta = gl.load(gates + anc * 2 * HV + HV + head)
        decayed = mat * exp_g
        prediction = _native_prediction(decayed, key[None, :], vcol, C, K, rows)
        update = (val - prediction) * beta
        mat = gl.fma(update[:, None], key[None, :], decayed)
        if (owned >> (anc - row)) & 1:
            q = gl.load(qk + (anc * 2 * H + qhead) * K + kk)
            value = gl.sum(mat * q[None, :], 1)
            gl.store(out + (anc * HV + head) * V + vcol, value)
