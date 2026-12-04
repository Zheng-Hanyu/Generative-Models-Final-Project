#!/usr/bin/env python3
"""Measure whether existing external-data adapters transfer to SpecBench validation."""
import argparse
import fcntl
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "klora/scripts"))
import unified_framework as uf
import evaluate_klora_cross_domain as core

DATA = ROOT / "data/klora/specbench_disjoint_20261203_01"
ADAPTERS = {
    "chat_multi": "chat_multi_r32_e8_20261201_02/merged",
    "chat_prefix128": "chat_prefix128_multi_r32_e8_20261201_03/merged",
    "mixed_multi": "mixed_multi_r32_e8_20261201_03/merged",
    "mixed_k5": "mixed_k5_r32_e8_20261201_03/merged",
    "mixed_k7": "mixed_k7_r32_e8_20261201_03/merged",
    "mixed_eos_multi": "mixed_eos_multi_r32_e8_20261201_03/merged",
    "specsplit_continue": "specsplit_qat_continue_e8_20261203_01/merged",
    "specsplit_continue2": "specsplit_qat_continue2_e8_20261203_01/merged",
    "specsplit_mixture": "specsplit_mixture_e2_20261203_02/merged",
    "specsplit_mixture_from_mixed": "specsplit_mixture_from_mixed_e2_20261203_02/merged",
    "specsplit_anchor128": "specsplit_anchor128_e2_20261203_01/merged",
    "specsplit_anchor128_from_continue2": "specsplit_anchor128_from_continue2_e2_20261203_01/merged",
    "specsplit_anchor128_selector": "specsplit_anchor128_selector_e2_20261203_01/merged",
}
DEFAULT_MODELS = [
    "chat_multi", "chat_prefix128", "mixed_multi", "mixed_k5", "mixed_k7",
    "mixed_eos_multi", "specsplit_continue",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True, choices=[0, 2, 3])
    parser.add_argument("--label", required=True)
    parser.add_argument("--models", nargs="+", choices=sorted(ADAPTERS), default=DEFAULT_MODELS)
    parser.add_argument("--validation-anchors", type=int, default=32)
    parser.add_argument("--stop-at-eos", action="store_true")
    parser.add_argument("--output-token-limit", type=int, default=0)
    args = parser.parse_args()
    assert args.validation_anchors > 0 and args.output_token_limit >= 0
    run = ROOT / "report/klora/runs" / args.label
    run.mkdir(parents=True, exist_ok=False)
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.time()
        try:
            prepared = [json.loads(line) for line in (DATA / "prepared_prompts.jsonl").read_text().splitlines()]
            validation = [row for row in prepared if row["split"] == "validation"]
            assert len(validation) == 48
            rows = [uf.read_json(DATA / (row["id"] + ".json")) for row in validation]
            assert not {row["question_id"] for row in rows} & set(uf.read_json(DATA / "split.json")["split_question_ids"]["test"])
            selected_adapters = {name: ADAPTERS[name] for name in args.models}
            core.ADAPTERS = {name: ROOT / "checkpoints/klora" / path / "adapter/adapter.safetensors"
                             for name, path in selected_adapters.items()}
            assert all(path.exists() for path in core.ADAPTERS.values())
            uf.write_json(run / "evaluation_config.json", {
                "models": ["original", *args.models], "adapters": {k: str(v) for k, v in core.ADAPTERS.items()},
                "validation_anchors": args.validation_anchors, "stop_at_eos": args.stop_at_eos,
                "output_token_limit": args.output_token_limit, "validation_samples": 48,
                "test_rows_used": 0,
            })
            uf.write_json(run / "status.json", {"state": "running", "pid": os.getpid(), "gpu": args.gpu})
            namespace = argparse.Namespace(gpu=args.gpu, port=24993)
            with uf.reserve_gpu(namespace) as gpu:
                import torch
                from safetensors.torch import load_file
                from transformers import AutoConfig
                from klora.training.lora import load_draft
                from klora.training.mxfp8_qat import (
                    SELECTOR_PARAMETERS, inject_mxfp8_qat, load_adapter,
                )
                from nemo_automodel.components.speculative.dflash.dflash2_core import DFlash2TrainerModule
                from nemo_automodel.components.speculative.dflash.cached_target import DFlashTargetTablesConfig

                class DiagnosticTrainer(DFlash2TrainerModule):
                    def _selector_scores(self, hidden, logits, target_ids):
                        scores, candidate_ids, target_index, hit = super()._selector_scores(hidden, logits, target_ids)
                        with torch.no_grad():
                            ids = candidate_ids.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
                            self.prefix_survival = (ids == target_ids[:, :, 1:]).float().cumprod(-1).mean((0, 1)).detach()
                        return scores, candidate_ids, target_index, hit

                torch.manual_seed(126451)
                selector_adapters = {
                    name for name, path in core.ADAPTERS.items()
                    if SELECTOR_PARAMETERS & set(load_file(str(path), device="cpu"))
                }
                uf.write_json(run / "selector_adapters.json", sorted(selector_adapters))
                draft = load_draft(core.CHECKPOINT, device="cuda")
                inject_mxfp8_qat(
                    draft, rank=32, alpha=64, quantize_frozen=True,
                    train_selector=bool(selector_adapters),
                )
                original_selector = {
                    name: parameter.detach().cpu().clone()
                    for name, parameter in draft.named_parameters() if name in SELECTOR_PARAMETERS
                }
                target = "/home/model/Qwen3.8-27B-FP8"
                target_config = AutoConfig.from_pretrained(target, local_files_only=True)
                stop_ids = uf.read_json(Path(target) / "generation_config.json")["eos_token_id"]
                stop_ids = {stop_ids} if isinstance(stop_ids, int) else set(stop_ids)
                tables = DFlashTargetTablesConfig(
                    embedding_key="model.language_model.embed_tokens.weight", lm_head_key="lm_head.weight",
                ).build(target, config=target_config, device=torch.device("cuda"), dtype=torch.bfloat16)

                def trainer(k):
                    draft.block_size = k + 1
                    draft.config.dflash_config["block_size"] = k + 1
                    return DiagnosticTrainer(
                        draft, tables.lm_head, tables.embed_tokens, 248070,
                        block_size=k + 1, attention_backend="sdpa", num_anchors=args.validation_anchors,
                        loss_decay_gamma=4.0, selector_loss_weight=1.0, sliding_window=2048,
                    ).to("cuda").eval()

                def batch(row):
                    data = load_file(row["feature_path"], device="cpu")
                    ids = data["token_ids"].unsqueeze(0).to("cuda")
                    hidden = data["hidden_states"].reshape(1, len(data["token_ids"]), -1).to("cuda", dtype=torch.bfloat16)
                    if args.output_token_limit:
                        limit = min(ids.shape[1], row["prompt_tokens"] + args.output_token_limit)
                        ids = ids[:, :limit]
                        hidden = hidden[:, :limit]
                    mask = torch.zeros_like(ids, dtype=torch.float32)
                    mask[:, row["prompt_tokens"]:] = 1
                    if args.stop_at_eos:
                        first_eos = next(
                            (i for i, token in enumerate(row["output_tokens"]) if token in stop_ids), None,
                        )
                        if first_eos is not None:
                            mask[:, row["prompt_tokens"] + first_eos + 1:] = 0
                    return ids, hidden, mask

                zero = {name: torch.zeros_like(parameter) for name, parameter in draft.named_parameters()
                        if name.endswith(("lora_A", "lora_B"))}
                result = {}
                detail = (run / "per_record.jsonl").open("w")
                try:
                    for model_name in ["original", *selected_adapters]:
                        # A selector-trained adapter must not leak selector tensors
                        # into a following backbone-only candidate.
                        draft.load_state_dict(original_selector, strict=False)
                        if model_name == "original":
                            draft.load_state_dict(zero, strict=False)
                        else:
                            load_adapter(draft, core.ADAPTERS[model_name])
                        result[model_name] = {}
                        for k in (5, 7):
                            wrapper = trainer(k)
                            values = []
                            with torch.no_grad():
                                for index, row in enumerate(rows):
                                    torch.manual_seed(7000 + index)
                                    metric = wrapper(*batch(row))
                                    value = {"accept_len": float(metric.accept_len), "accuracy": float(metric.accuracy),
                                             "candidate_recall": float(metric.candidate_recall)}
                                    values.append(value)
                                    detail.write(json.dumps({"model": model_name, "k": k, "id": row["id"],
                                                             "category": row["category"], **value}) + "\n")
                            result[model_name][str(k)] = {
                                key: sum(value[key] for value in values) / len(values)
                                for key in ("accept_len", "accuracy", "candidate_recall")
                            }
                            print(model_name, "K", k, result[model_name][str(k)], flush=True)
                        uf.write_json(run / "partial.json", result)
                finally:
                    detail.close()
                comparisons = {}
                for name in selected_adapters:
                    comparisons[name] = {}
                    for k in ("5", "7"):
                        original = result["original"][k]["accept_len"]
                        comparisons[name][k] = {
                            "over_original": result[name][k]["accept_len"] / original,
                        }
                        if "specsplit_continue" in result:
                            comparisons[name][k]["over_specsplit_continue"] = (
                                result[name][k]["accept_len"] / result["specsplit_continue"][k]["accept_len"]
                            )
                    comparisons[name]["geomean_over_original"] = (
                        comparisons[name]["5"]["over_original"] * comparisons[name]["7"]["over_original"]
                    ) ** 0.5
                uf.write_json(run / "result.json", {"state": "completed", "validation_samples": len(rows),
                                                     "metrics": result, "comparisons": comparisons,
                                                     "validation_anchors": args.validation_anchors,
                                                     "stop_at_eos": args.stop_at_eos,
                                                     "output_token_limit": args.output_token_limit,
                                                     "gpu": gpu, "elapsed_seconds": time.time() - started})
            uf.write_json(run / "status.json", {"state": "completed", "exit_code": 0, "pid": os.getpid(),
                                                 "finished_at": time.time()})
            (run / "exit_code").write_text("0\n")
        except BaseException as error:
            uf.write_json(run / "failure.json", {"error": repr(error), "traceback": traceback.format_exc()})
            uf.write_json(run / "status.json", {"state": "failed", "exit_code": 1, "error": repr(error),
                                                 "finished_at": time.time()})
            (run / "exit_code").write_text("1\n")
            raise


if __name__ == "__main__":
    main()
