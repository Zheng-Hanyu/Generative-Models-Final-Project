"""Blackwell NVFP4 MLP view used only by the provisional TLV pass (TP1)."""
import json
from pathlib import Path

import torch
from safetensors import safe_open
from vllm import _custom_ops as ops


class Projection:
    def __init__(self, weights):
        w = torch.cat(weights) if len(weights) > 1 else weights[0]
        wscale = 2688. / w.abs().amax().float().clamp_min(1e-8)
        self.w, self.ws = ops.scaled_fp4_quant(w, wscale, backend="cutlass")
        # Per-group activation scales handle the local dynamic range. The
        # global factor sets their E4M3 range without a per-step reduction.
        self.input_global_scale_inv = wscale.new_tensor(16.)
        self.alpha = (wscale * self.input_global_scale_inv).reciprocal()

    def __call__(self, x):
        q, scale = ops.scaled_fp4_quant(x.contiguous(), self.input_global_scale_inv, backend="cutlass")
        return ops.cutlass_scaled_fp4_mm(q, self.w, scale, self.ws, self.alpha, x.dtype)

    def silu_down(self, x):
        from vllm.model_executor.layers.fusion.fused_act_quant import _silu_and_mul_nvfp4_dynamic
        packed = _silu_and_mul_nvfp4_dynamic(x, self)
        return ops.cutlass_scaled_fp4_mm(packed.data, self.w, packed.scale, self.ws, self.alpha, x.dtype)


class WeightOnlyProjection:
    """Asymmetric INT4 groups of 128 with BF16 activations in Marlin."""

    def __init__(self, weights):
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            marlin_make_workspace_new, marlin_permute_scales, marlin_zero_points,
            MARLIN_MAX_BLOCKS_PER_SM,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            pack_quantized_values_into_int32, quantize_weights,
        )
        from vllm.scalar_type import scalar_types
        w = torch.cat(weights) if len(weights) > 1 else weights[0]
        self.n, self.k = w.shape
        self.dtype = scalar_types.uint4
        _, quant, scales, zeros = quantize_weights(w.T, self.dtype, 128, zero_points=True)
        packed = pack_quantized_values_into_int32(quant, self.dtype).contiguous()
        self.w = ops.gptq_marlin_repack(packed, self.k, self.n, 4)
        self.scale = marlin_permute_scales(scales, self.k, self.n, 128)
        self.zeros = marlin_zero_points(zeros, self.k//128, self.n, 4)
        self.workspace = marlin_make_workspace_new(w.device, MARLIN_MAX_BLOCKS_PER_SM)

    def __call__(self, x):
        from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_gptq_marlin_linear
        return apply_gptq_marlin_linear(x, self.w, self.scale, self.zeros,
                                       self.workspace, self.dtype, self.n, self.k)


def load(model, root, device, weight_only=False):
    root = Path(root)
    files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    config = json.loads((root / "config.json").read_text())["quantization_config"]
    br, bc = config["weight_block_size"]

    def tensor(key):
        with safe_open(root / files[key], framework="pt", device="cpu") as shard:
            return shard.get_tensor(key).to(device)

    def weight(prefix):
        fp8 = tensor(prefix + ".weight")
        scale = tensor(prefix + ".weight_scale_inv")
        rows, cols = fp8.shape
        blocks = fp8.reshape(rows//br, br, cols//bc, bc).float()
        blocks.mul_(scale[:, None, :, None])
        return blocks.reshape(rows, cols).bfloat16()

    views = {}
    projection = WeightOnlyProjection if weight_only else Projection
    for i, block in enumerate(model.layers):
        prefix = f"model.language_model.layers.{i}.mlp."
        gate_up = projection([weight(prefix + name) for name in ("gate_proj", "up_proj")])
        down = projection([weight(prefix + "down_proj")])
        views[block.mlp] = gate_up, down
    return views


def attention_projections(model, weight_only=False):
    """Build Q-pass views from live vLLM weights after TP fusion and loading."""
    views = {}
    projection = WeightOnlyProjection if weight_only else Projection
    for block in model.layers:
        attention = block.linear_attn if block.layer_type == "linear_attention" else block.self_attn
        for layer in attention.modules():
            method = getattr(layer, "quant_method", None)
            kernel = getattr(method, "fp8_linear", None)
            if type(kernel).__name__ != "CutlassFp8BlockScaledMMKernel":
                continue
            params = kernel._get_layer_params(layer)
            br, bc = method.weight_block_size
            weight = params.weight
            rows, cols = weight.shape
            if rows % br or cols % bc:
                continue
            scale = params.block_scale
            if scale.shape != (rows//br, cols//bc):
                raise ValueError("Unexpected CUTLASS FP8 attention weight scale layout")
            dense = weight.reshape(rows//br, br, cols//bc, bc).float()
            dense.mul_(scale[:, None, :, None])
            views[layer] = projection([dense.reshape(rows, cols).bfloat16()])
    if not views:
        raise ValueError("No target attention projections matched the Q-pass format")
    return views
