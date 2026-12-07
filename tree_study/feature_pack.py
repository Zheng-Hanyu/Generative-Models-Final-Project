"""Gather accepted tree features directly into the DFlash context projection input."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(taps, strides: tl.constexpr, path, dest, first, width: tl.constexpr,
          kept: tl.constexpr, path_stride, trees, hidden: tl.constexpr,
          out_stride, block: tl.constexpr):
    row = tl.program_id(0) + first
    req = row // width
    pos = row % width
    selected = (req < trees) & (pos < kept)
    ancestor = tl.load(path + req * path_stride + pos, mask=selected, other=0)
    src = tl.where(selected, req * width + ancestor, row)
    col = tl.program_id(1) * block + tl.arange(0, block)
    for layer in tl.static_range(len(taps)):
        values = tl.load(taps[layer] + src * strides[layer] + col, col < hidden, 0)
        tl.store(dest + tl.program_id(0) * out_stride + layer * hidden + col,
                 values, col < hidden)


def pack(taps, paths, width, first, end, out=None):
    rows = end - first
    hidden = taps[0].size(1)
    if out is None:
        out = taps[0].new_empty((rows, len(taps) * hidden))
    if rows:
        _pack[(rows, triton.cdiv(hidden, 256))](
            tuple(taps), tuple(t.stride(0) for t in taps), paths, out, first,
            width, paths.size(1), paths.stride(0), paths.size(0), hidden,
            out.stride(0), 256)
    return out
