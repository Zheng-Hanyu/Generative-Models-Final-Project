"""Two-pass WY on vLLM's normalized Q/K, exponential decay and paged state slots."""
import os

import torch
import triton
import triton.language as tl
from gdn_wy import _solve

USE_PDL = os.getenv("TREE_WY_PDL") == "1"
HEADS_PER_CTA = 3 if os.getenv("TREE_WY_SHARE_GRAM") == "1" else 1


@triton.jit
def _coeff(QK, Gates, Anc, Effective, W, N: tl.constexpr, P: tl.constexpr, PDL: tl.constexpr,
           Offsets, HEADS: tl.constexpr):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    req, first_head = tl.program_id(0), tl.program_id(1) * HEADS
    t = tl.arange(0, P)
    k = tl.arange(0, 128)
    start = req*N if Offsets is None else tl.load(Offsets+req)
    width = N if Offsets is None else tl.load(Offsets+req+1)-start
    row = start + t
    ptr = QK + (row[:, None]*32 + first_head//3)*128 + k[None, :]
    q = tl.load(ptr, t[:, None] < width, 0)
    key = tl.load(ptr + 16*128, t[:, None] < width, 0)
    mask = tl.load(Anc + row, t < width, 0).to(tl.uint32)
    incl = (((mask[:, None] >> t[None, :]) & 1) != 0)
    eye = t[:, None] == t[None, :]
    kk = tl.dot(key, tl.trans(key), input_precision="tf32")
    qk = tl.dot(q, tl.trans(key), input_precision="tf32")
    for h in tl.static_range(HEADS):
        head = first_head + h
        decay = tl.load(Gates + row*96 + head, t < width, 1)
        beta = tl.load(Gates + row*96 + 48 + head, t < width, 0)
        gamma = tl.sum(tl.where(incl, tl.log(tl.maximum(decay, 1.e-30))[None, :], 0.), 1)
        relative = tl.exp(tl.minimum(0., gamma[:, None] - gamma[None, :]))
        lower = tl.where(incl & ~eye, beta[:, None] * relative * kk, 0.)
        inv_beta = _solve(lower, tl.where(eye, beta[:, None], 0.), N-1 if HEADS == 3 else P-1)
        weights = tl.dot(tl.where(incl, relative*qk, 0.), inv_beta, input_precision="tf32")
        eg = tl.exp(gamma)
        effective = q*eg[:, None] - tl.dot(weights, key*eg[:, None], input_precision="tf32")
        group = req*48 + head
        tl.store(W + (group*P+t[:, None])*P+t[None, :], weights)
        tl.store(Effective + (group*P+t[:, None])*128+k[None, :], effective)


@triton.jit
def _apply(Effective, W, X, State, Slots, Previous, Out, N: tl.constexpr,
           P: tl.constexpr, SS: tl.constexpr, SR: tl.constexpr, BV: tl.constexpr,
           PDL: tl.constexpr, Offsets):
    req, head, vtile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    t = tl.arange(0, P)
    k = tl.arange(0, 128)
    v = vtile*BV + tl.arange(0, BV)
    slot = tl.load(Slots + req*SR + tl.load(Previous+req)-1).to(tl.int64)
    h = tl.load(State + slot*SS + (head*128+v[None, :])*128+k[:, None])
    start = req*N if Offsets is None else tl.load(Offsets+req)
    width = N if Offsets is None else tl.load(Offsets+req+1)-start
    row = start + t
    val = tl.load(X + row[:, None]*10240 + 4096 + head*128+v[None, :], t[:, None] < width, 0)
    if PDL:
        # State and V belong to earlier stream work. Only the two coefficient
        # tensors are produced by the immediately preceding grid.
        tl.extra.cuda.gdc_wait()
    group = req*48 + head
    q = tl.load(Effective + (group*P+t[:, None])*128+k[None, :])
    weights = tl.load(W + (group*P+t[:, None])*P+t[None, :])
    out = tl.dot(q,h,input_precision="tf32") + tl.dot(weights,val.to(tl.float32),input_precision="tf32")
    tl.store(Out + (row[:, None]*48+head)*128+v[None, :],out,t[:, None]<width)


def verify(x, qk, gates, ancestors, slots, previous, state, out, batch, n, stride, offsets=None):
    p = max(16, triton.next_power_of_2(n))
    effective = torch.empty((batch,48,p,128), device=x.device, dtype=torch.float32)
    weights = torch.empty((batch,48,p,p), device=x.device, dtype=torch.float32)
    _coeff[(batch,48//HEADS_PER_CTA)](qk, gates, ancestors, effective, weights, n, p,
                                      USE_PDL, offsets, HEADS_PER_CTA)
    _apply[(batch,48,2)](effective, weights, x, state, slots, previous, out,
                         n, p, state.stride(0), stride, 64, USE_PDL, offsets, launch_pdl=USE_PDL)
