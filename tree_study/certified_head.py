"""Attach the deployment-independent SpecPilot screen to vLLM's TP1 target head."""
import importlib.util
from pathlib import Path
import sys

import torch


def batch_argmax():
    name = "specpilot_db_argmax"
    if name not in sys.modules:
        path = (Path(__file__).resolve().parents[1] / "src/SpecPilot/settings"
                / "h100_batch_qwen38-27b-fp8_dflash2/files/python/sglang/srt/speculative"
                / "specpilot_db_argmax.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].row_argmax


def prepare(state, rows):
    model = state.model
    language = getattr(model, "language_model", model)
    head = language.lm_head
    processor = language.logits_processor
    if head.tp_size != 1 or processor.soft_cap is not None or processor.scale != 1:
        raise ValueError("The certified head requires the unscaled TP1 target logits")
    # Remove engine padding before establishing upper bounds over vocabulary rows.
    w = head.weight[:processor.org_vocab_size]
    if w.dtype != torch.bfloat16 or not w.is_contiguous():
        raise ValueError("The SpecPilot screening kernel requires contiguous BF16 head rows")
    name = "specpilot_d4_lmhead"
    if name not in sys.modules:
        path = (Path(__file__).resolve().parents[1] / "src/SpecPilot/settings"
                / "h100_c1_qwen38-27b_dflash2/files/python/sglang/kernels/ops/gemm"
                / "specpilot_d4_lmhead.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].CertifiedArgmaxHead(w, max_rows=rows)
