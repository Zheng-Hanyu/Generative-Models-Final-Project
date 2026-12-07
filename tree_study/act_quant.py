"""Produce vLLM CUTLASS block-FP8 input directly from the target MLP gate."""
import torch
import triton
import triton.language as tl


@triton.jit
def _act_quant(gate, out, scales, rows, width: tl.constexpr, scale_stride,
               group: tl.constexpr, row_tile: tl.constexpr):
    r = tl.program_id(0) * row_tile + tl.arange(0, row_tile)
    g = tl.program_id(1)
    c = g * group + tl.arange(0, group)
    loc = r[:, None]*2*width+c[None, :]
    x = tl.load(gate+loc, r[:, None] < rows, 0).to(tl.float32)
    u = tl.load(gate+loc+width, r[:, None] < rows, 0).to(tl.float32)
    activated = (x*tl.sigmoid(x)).to(tl.bfloat16).to(tl.float32)
    y = (activated*u).to(tl.bfloat16).to(tl.float32)
    scale = tl.div_rn(tl.maximum(tl.max(tl.abs(y), 1), 1.e-10), 448.)
    inv_scale = tl.div_rn(1., scale)
    q = tl.maximum(-448., tl.minimum(448., y*inv_scale[:, None]))
    tl.store(out+r[:, None]*width+c[None, :], q, r[:, None] < rows)
    tl.store(scales+g*scale_stride+r, scale, r < rows)


def quantize(gate):
    rows, twice = gate.shape
    width = twice//2
    assert gate.dtype == torch.bfloat16 and gate.is_contiguous() and width % 128 == 0
    q = torch.empty((rows, width), device=gate.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((width//128, rows), device=gate.device, dtype=torch.float32).T
    _act_quant[(triton.cdiv(rows, 8), width//128)](
        gate, q, s, rows, width, s.stride(1), 128, 8)
    return q, s


def target_mlp(layer, x):
    gate, _ = layer.gate_up_proj(x)
    kernel = layer.down_proj.quant_method.fp8_linear
    params = kernel._get_layer_params(layer.down_proj)
    q, scale = quantize(gate)
    return kernel.apply_block_scaled_mm(q, params.weight, scale, params.block_scale)
