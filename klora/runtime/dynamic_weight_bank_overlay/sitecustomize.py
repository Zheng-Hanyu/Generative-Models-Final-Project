"""Per-K resident DFlash2 models with isolated capture artifacts.

All compared methods use this same mechanism. A bank map may point every K at
one checkpoint (Original/shared), or at K-specific checkpoints (specialists).
Only context-producing state and KV caches are shared; each bank retains its
own fully initialized native model wrapper and Parameters. The active vLLM
configuration may use eager FULL CUDA Graph capture rather than torch.compile.
"""
import copy
import importlib.util
import json
import os
from pathlib import Path

if os.environ.get("KLORA_TRUE_WIDTH") == "1" and os.environ.get("KLORA_DYNAMIC_WEIGHT_BANKS"):
    import torch
    from vllm.config import SpeculativeConfig
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from vllm.v1.worker.gpu.spec_decode.dflash.utils import load_dflash_model
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

    paths = {
        int(k): str(v)
        for k, v in json.loads(os.environ["KLORA_DYNAMIC_WEIGHT_BANKS"]).items()
    }
    cache_root = os.environ.get("KLORA_BANK_COMPILE_CACHE_ROOT")
    if not cache_root:
        raise RuntimeError("KLORA_BANK_COMPILE_CACHE_ROOT is required for weight banks")
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    spec = importlib.util.spec_from_file_location(
        "klora_true_width_for_weight_banks",
        Path(__file__).resolve().parents[1] / "true_width_overlay/sitecustomize.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original_load = DFlashSpeculator.load_model
    original_set_attn = DFlashSpeculator.set_attn

    def named_tensors(module):
        result = dict(module.named_parameters())
        result.update(dict(module.named_buffers()))
        return result

    def frozen_context_state(model):
        inner = model.model
        result = {
            "hidden_norm": inner._hidden_norm_weight,
            "k_norm": inner._k_norm_weights,
            "rope": inner._rope_cos_sin_cache,
        }
        for name in ("_fused_kv_weight", "_fused_kv_bias"):
            tensor = getattr(inner, name, None)
            if tensor is not None:
                result[name] = tensor
        for prefix, module in (
            ("context", inner._context_kv_proj),
            ("fc", getattr(inner, "fc", None)),
        ):
            if module is None:
                continue
            for name, tensor in named_tensors(module).items():
                result[f"{prefix}.{name}"] = tensor
        for index, layer in enumerate(inner.layers):
            for conv_name, conv in (
                ("attention_conv", layer.attention_conv),
                ("mlp_conv", layer.mlp_conv),
            ):
                for name, tensor in named_tensors(conv).items():
                    result[f"layer{index}.{conv_name}.{name}"] = tensor
        return result

    def layout(model):
        return {
            name: (tuple(p.shape), str(p.dtype), str(p.device), tuple(p.stride()))
            for name, p in model.named_parameters()
        }

    def compiled_metadata(k, model):
        wrapper = model.model
        for attribute in ("do_not_compile", "vllm_config"):
            if not hasattr(wrapper, attribute):
                raise AssertionError(f"K{k} model has no fully initialized native wrapper: {attribute}")
        compiled_callable = getattr(wrapper, "_compiled_callable", None)
        return {
            "path": paths[k],
            "model_object": id(model),
            "native_model_object": id(wrapper),
            "compiled_callable_object": (
                id(compiled_callable) if compiled_callable is not None else None
            ),
            "first_compile": getattr(wrapper, "first_compile", None),
            "execution": "eager" if wrapper.do_not_compile else "compiled",
            "planned_compile_cache_dir": str(cache_root / f"k{k}"),
        }

    def load_model(self, target_model):
        primary_k = self.num_speculative_steps
        if self.draft_model_config.model != paths[primary_k]:
            raise AssertionError((self.draft_model_config.model, paths))
        static = self.vllm_config.compilation_config.static_forward_context
        memo = {id(static): static}
        bank_configs = {
            k: copy.deepcopy(self.vllm_config, memo)
            for k in paths
            if k != primary_k
        }
        original_load(self, target_model)

        primary = self.model
        primary_inner = primary.model
        static = primary.model.vllm_config.compilation_config.static_forward_context
        saved_static = dict(static)
        registered = set(self.draft_attn_layer_names)
        for key in registered:
            static.pop(key, None)

        banks = {primary_k: primary}
        try:
            for k in sorted(set(paths) - {primary_k}):
                fresh = SpeculativeConfig(
                    method="dflash",
                    model=paths[k],
                    num_speculative_tokens=primary_k,
                    quantization="mxfp8",
                    draft_sample_method=self.speculative_config.draft_sample_method,
                    attention_backend=self.speculative_config.attention_backend,
                    target_model_config=bank_configs[k].model_config,
                    target_parallel_config=bank_configs[k].parallel_config,
                )
                bank_config = bank_configs[k]
                bank_config.speculative_config = fresh
                bank_config.compilation_config.cudagraph_capture_sizes = None
                bank_config.compilation_config.max_cudagraph_capture_size = None
                bank_config.compilation_config.static_forward_context = static
                assert fresh.draft_model_config.model == paths[k]
                assert fresh.draft_model_config.quantization == "mxfp8"
                assert fresh.draft_model_config.hf_config.dflash_config is not None
                banks[k] = load_dflash_model(target_model, bank_config)
                for key in registered:
                    static.pop(key, None)
        finally:
            for key in list(static):
                if key not in saved_static:
                    del static[key]
            static.update(saved_static)

        if set(banks) != set(paths):
            raise AssertionError((sorted(banks), sorted(paths)))
        if len({id(bank.model) for bank in banks.values()}) != len(banks):
            raise AssertionError("Banks must own distinct native model objects")
        callables = [
            getattr(bank.model, "_compiled_callable", None)
            for bank in banks.values()
        ]
        if any(callable_ is not None for callable_ in callables):
            if any(callable_ is None for callable_ in callables):
                raise AssertionError("Banks mix compiled and eager model wrappers")
            if len({id(callable_) for callable_ in callables}) != len(banks):
                raise AssertionError("Compiled banks must own distinct compiled callables")
        for k, bank in banks.items():
            if layout(bank) != layout(primary):
                raise AssertionError(f"K{k} parameter layout/device metadata differs from K{primary_k}")

        reference_frozen = frozen_context_state(primary)
        kv_parity_checks = 0
        with torch.inference_mode():
            for k, bank in banks.items():
                if bank.model.embed_tokens is not primary_inner.embed_tokens:
                    raise AssertionError(f"K{k} replaced the target embedding")
                if bank.lm_head is not primary.lm_head:
                    raise AssertionError(f"K{k} replaced the target LM head")
                frozen = frozen_context_state(bank)
                if set(frozen) != set(reference_frozen):
                    raise AssertionError(f"K{k} frozen-state keys differ")
                for name in reference_frozen:
                    if not torch.equal(frozen[name], reference_frozen[name]):
                        raise AssertionError(f"K{k} changed frozen context-producing tensor {name}")

            hidden_size = primary_inner.config.hidden_size
            hidden = torch.linspace(
                -1, 1, hidden_size, device=self.device, dtype=torch.bfloat16
            ).reshape(1, -1)
            for layer_index in range(len(primary_inner.layers)):
                reference_attention = primary_inner.layers[layer_index].self_attn
                reference_output = reference_attention.qkv_proj(hidden)
                if isinstance(reference_output, tuple):
                    reference_output = reference_output[0]
                reference_kv = reference_output[..., reference_attention.q_size :]
                for k, bank in banks.items():
                    attention = bank.model.layers[layer_index].self_attn
                    output = attention.qkv_proj(hidden)
                    if isinstance(output, tuple):
                        output = output[0]
                    if not torch.equal(output[..., attention.q_size :], reference_kv):
                        raise AssertionError(f"K{k} layer {layer_index} live K/V projection differs")
                    kv_parity_checks += 1

        # All banks execute the primary attention/KV-cache objects. Their own
        # duplicate attention registrations were removed after loading.
        for bank in banks.values():
            for primary_layer, bank_layer in zip(primary_inner.layers, bank.model.layers):
                bank_layer.self_attn.attn = primary_layer.self_attn.attn

        self._weight_banks = banks
        self._weight_bank_paths = paths
        self._active_weight_bank = None
        self._weight_bank_audit = {
            "banks": {str(k): compiled_metadata(k, bank) for k, bank in banks.items()},
            "frozen_context_tensors_equal": True,
            "live_kv_projection_checks": kv_parity_checks,
            "shared_attention_layer_count": len(primary_inner.layers),
        }

        self._weight_bank_capture_state = {}

        def activate(k):
            if k not in self._weight_banks:
                raise AssertionError((k, sorted(self._weight_banks)))
            bank = self._weight_banks[k]
            bank.model.vllm_config.compilation_config.cache_dir = str(cache_root / f"k{k}")
            self.model = bank
            self._active_weight_bank = k
            self._convs = self._specialist_convs[k]
            if hasattr(self, "_audit"):
                self._audit["weight_bank_config"] = self._weight_bank_audit

        def after_capture(k):
            bank = self._weight_banks[k]
            self._weight_bank_capture_state[str(k)] = {
                "first_compile": getattr(bank.model, "first_compile", None),
                "compiled": bool(getattr(bank.model, "compiled", False)),
                "execution": "eager" if bank.model.do_not_compile else "compiled",
                "compile_cache_dir": bank.model.vllm_config.compilation_config.cache_dir,
            }
            self._audit["weight_bank_capture_state"] = dict(
                self._weight_bank_capture_state
            )

        self._klora_activate_budget = activate
        self._klora_after_capture = after_capture
        # Build each list from the actual active bank after the base true-width
        # initializer has created its sampler/buffer sets.
        original_init = DFlash2Speculator.init_cudagraph_manager

        def init_with_bank_convs(self, mode):
            self._convs_by_k = {
                k: [
                    conv
                    for layer in bank.model.layers
                    for conv in (layer.attention_conv, layer.mlp_conv)
                ]
                for k, bank in self._weight_banks.items()
            }
            self._specialist_convs = self._convs_by_k
            original_init(self, mode)
            self._audit["weight_bank_config"] = self._weight_bank_audit

        DFlash2Speculator.init_cudagraph_manager = init_with_bank_convs
        original_capture = DFlash2Speculator.capture

        def capture_with_bank_audit(self):
            original_capture(self)
            self._audit["weight_bank_capture_state"] = dict(
                self._weight_bank_capture_state
            )
            self._audit["weight_bank_active_at_capture_end"] = self._active_weight_bank
            module.dump()

        DFlash2Speculator.capture = capture_with_bank_audit

    def selected_weights(self):
        inner = self.model.model
        layer = inner.layers[0]
        attention = layer.self_attn
        tensors = {
            "qkv_weight": attention.qkv_proj.weight,
            "gate_up_weight": layer.mlp.gate_up_proj.weight,
            "down_weight": layer.mlp.down_proj.weight,
            "selector_hidden": inner.candidate_selector.hidden_projection.weight,
            "predecessor": inner.candidate_selector.predecessor_codebook,
            "successor": inner.candidate_selector.successor_codebook,
        }
        if inner._context_kv_proj is not None:
            tensors["context_kv_weight"] = inner._context_kv_proj.weight
        elif inner._fused_kv_weight is not None:
            tensors["fused_kv_weight"] = inner._fused_kv_weight
        return {
            name: {
                "ptr": tensor.data_ptr(),
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
            }
            for name, tensor in tensors.items()
        }

    def set_attn(self, *args, **kwargs):
        original_set_attn(self, *args, **kwargs)
        primary = self._weight_banks[self.num_speculative_steps]
        shared = [layer.self_attn.attn for layer in primary.model.layers]
        for k, bank in self._weight_banks.items():
            if len(bank.model.layers) != len(shared):
                raise AssertionError(f"K{k} attention layer count differs")
            bank.model._attn_layers = shared
            for layer, attention in zip(bank.model.layers, shared, strict=True):
                layer.self_attn.attn = attention
        self._weight_bank_audit["attention_and_kv_cache_shared"] = True

    DFlashSpeculator.load_model = load_model
    DFlashSpeculator.set_attn = set_attn
    DFlash2Speculator._klora_weight_ptrs = selected_weights
