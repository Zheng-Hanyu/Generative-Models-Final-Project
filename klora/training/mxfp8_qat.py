"""Deployment-aware MXFP8 weight QAT for the published DFlash2 K-LoRA model."""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from klora.training.lora import TARGET_MODULES, LoRALinear
from klora.training.mxfp8 import mxfp8_qdq, mxfp8_qdq_ste

FROZEN_QUANTIZED_MODULES = {"k_proj", "v_proj", "kernel_projection", "fc"}
SELECTOR_PARAMETERS = {
    "candidate_selector.predecessor_codebook",
    "candidate_selector.successor_codebook",
    "candidate_selector.hidden_projection.weight",
}


class MXFP8LoRALinear(LoRALinear):
    def effective_weight(self):
        delta = self.lora_B.float() @ self.lora_A.float() * (self.alpha / self.rank)
        return (self.base.weight.detach().float() + delta).to(self.base.weight.dtype)

    def forward(self, x):
        weight = mxfp8_qdq_ste(self.effective_weight())
        return F.linear(x, weight, self.base.bias)


class FrozenMXFP8Linear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.register_buffer("quantized_weight", mxfp8_qdq(base.weight), persistent=False)

    def forward(self, x):
        return F.linear(x, self.quantized_weight, self.base.bias)


def inject_mxfp8_qat(model, rank=32, alpha=64, quantize_frozen=True, train_selector=False):
    model.requires_grad_(False)
    adapted = []
    frozen = []
    for name, layer in list(model.named_modules()):
        leaf = name.rsplit(".", 1)[-1]
        if not isinstance(layer, nn.Linear):
            continue
        if leaf not in TARGET_MODULES and not (quantize_frozen and leaf in FROZEN_QUANTIZED_MODULES):
            continue
        parent = model.get_submodule(name.rpartition(".")[0])
        attribute = name.rpartition(".")[2]
        if leaf in TARGET_MODULES:
            replacement = MXFP8LoRALinear(layer, rank, alpha)
            adapted.append(name)
        else:
            replacement = FrozenMXFP8Linear(layer)
            frozen.append(name)
        setattr(parent, attribute, replacement)
    assert len(adapted) == 25, adapted
    assert len(frozen) == (21 if quantize_frozen else 0), frozen
    if train_selector:
        parameters = dict(model.named_parameters())
        assert SELECTOR_PARAMETERS <= set(parameters)
        for name in SELECTOR_PARAMETERS:
            parameters[name].requires_grad_(True)
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    allowed = SELECTOR_PARAMETERS if train_selector else set()
    assert trainable and all(name.endswith(("lora_A", "lora_B")) or name in allowed for name in trainable)
    return {
        "modules": adapted,
        "quantized_frozen_modules": frozen,
        "rank": rank,
        "alpha": alpha,
        "trainable_parameters": sum(parameter.numel() for parameter in trainable.values()),
        "trainable_selector_parameters": sorted(SELECTOR_PARAMETERS) if train_selector else [],
        "weight_qdq": "mxfp8_e4m3_ue8m0_group32_after_bf16_merge",
        "activation_qdq": False,
        "export": "raw_merged_bf16_for_native_vllm_online_quantization",
    }


def load_adapter(model, path):
    adapter = load_file(str(path), device="cpu")
    lora_expected = {name for name, _ in model.named_parameters() if name.endswith(("lora_A", "lora_B"))}
    selector_expected = {name for name, parameter in model.named_parameters()
                         if name in SELECTOR_PARAMETERS and parameter.requires_grad}
    assert lora_expected <= set(adapter), sorted(lora_expected - set(adapter))
    assert set(adapter) <= lora_expected | selector_expected, sorted(set(adapter) - lora_expected - selector_expected)
    incompatible = model.load_state_dict(adapter, strict=False)
    assert not incompatible.unexpected_keys
    assert not any(name.endswith(("lora_A", "lora_B")) for name in incompatible.missing_keys)
    assert any(parameter.detach().abs().sum() > 0 for name, parameter in model.named_parameters() if name.endswith("lora_B"))
    return {"path": str(path), "tensors": len(adapter),
            "selector_tensors_loaded": len(set(adapter) & selector_expected)}


def export_mxfp8_qat(model, checkpoint, output):
    """Export raw merged BF16; vLLM performs the same native MXFP8 conversion at load."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    state = load_file(str(Path(checkpoint) / "model.safetensors"), device="cpu")
    changed = []
    for name, module in model.named_modules():
        if isinstance(module, MXFP8LoRALinear):
            state[name + ".weight"] = module.effective_weight().detach().cpu().contiguous()
            changed.append(name + ".weight")
    parameters = dict(model.named_parameters())
    for name in sorted(SELECTOR_PARAMETERS):
        if name in parameters and parameters[name].requires_grad:
            state[name] = parameters[name].detach().cpu().contiguous()
            changed.append(name)
    assert len(changed) in (25, 28)
    save_file(state, str(output / "model.safetensors"))
    (output / "config.json").write_text((Path(checkpoint) / "config.json").read_text())
    adapter = {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()
               if name.endswith(("lora_A", "lora_B")) or
               (name in SELECTOR_PARAMETERS and parameters[name].requires_grad)}
    (output / "adapter").mkdir()
    save_file(adapter, str(output / "adapter" / "adapter.safetensors"))
    return changed
