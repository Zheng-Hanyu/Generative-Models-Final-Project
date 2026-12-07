"""SpecPilot's draft-only reduced vocabulary and FP8 linears on vLLM CUTLASS."""
import json
from pathlib import Path

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.logits_processor import _topk


class DraftLinear:
    def __init__(self, weight, rows=None):
        count = len(weight) if rows is None else len(rows)
        self.weight = torch.empty((count, weight.shape[1]), device=weight.device,
                                  dtype=torch.float8_e4m3fn)
        self.scale = torch.empty((count, 1), device=weight.device, dtype=torch.float32)
        for i in range(0, count, 2048):
            span = slice(i, min(i + 2048, count))
            chunk = weight[span] if rows is None else weight.index_select(0, rows[span])
            fp8, scale = ops.scaled_fp8_quant(chunk.contiguous(), use_per_token_if_dynamic=True)
            self.weight[span].copy_(fp8)
            self.scale[span].copy_(scale)

    def apply(self, layer, x, bias=None):
        shape = x.shape
        flat = x.reshape(-1, shape[-1]).contiguous()
        fp8, scale = ops.scaled_fp8_quant(flat, use_per_token_if_dynamic=True)
        output = ops.cutlass_scaled_mm(fp8, self.weight.T, scale, self.scale.T, x.dtype, bias)
        return output.view(*shape[:-1], self.weight.shape[0])


def calibrated_head(head, vocab):
    source = (Path(__file__).resolve().parents[1] /
              "src/SpecPilot/settings/h100_c1_qwen38-27b_dflash2/files/python/sglang"
              "/kernels/ops/speculative/dflash_de_calib_vocab.json")
    ranking = json.loads(source.read_text())["ranked_ids"]
    size = min(98304, vocab)
    chosen = set(range(248000, vocab))
    for token in (*ranking, *range(vocab)):
        if len(chosen) >= size:
            break
        if 0 <= token < vocab:
            chosen.add(token)
    rows = torch.tensor(sorted(chosen), device=head.weight.device)
    return DraftLinear(head.weight, rows), rows


def install(spec, mode):
    model = spec.model
    proc = model.candidate_logits_processor
    assert model.lm_head.tp_size == 1
    if mode in ("head", "all"):
        head, rows = calibrated_head(model.lm_head, proc.org_vocab_size)

        def candidates(hidden):
            scores = head.apply(None, hidden)
            values, local_ids = _topk(scores, spec.top_k)
            values = values.float() * proc.scale
            if proc.soft_cap is not None:
                values = torch.tanh(values / proc.soft_cap) * proc.soft_cap
            return rows[local_ids.long()], values

        model.compute_candidates = candidates
    if mode in ("backbone", "all"):
        for block in model.model.layers:
            for layer in (block.self_attn.qkv_proj, block.self_attn.o_proj,
                          block.mlp.gate_up_proj, block.mlp.down_proj):
                layer.quant_method = DraftLinear(layer.weight)
