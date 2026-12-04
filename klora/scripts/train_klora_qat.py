#!/usr/bin/env python3
"""Continue Matched Multi K-LoRA with deployment-matched MXFP8 weight QAT."""
import argparse, fcntl, hashlib, json, math, os, random, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import unified_framework as uf


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    uf.write_json(path, data)


def wait_ready(path, deadline):
    while time.time() < deadline:
        if path.exists():
            state = uf.read_json(path)
            if state.get("state") == "completed":
                return state
            if state.get("state") == "failed":
                raise RuntimeError(f"Prerequisite failed: {path}: {state}")
        time.sleep(10)
    raise TimeoutError(f"Prerequisite did not finish: {path}")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True, choices=[0, 2, 3])
    parser.add_argument("--budgets", nargs="+", type=int, default=[5, 7])
    parser.add_argument("--label", required=True)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--validation-samples", type=int, default=100)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/klora/native_target_pilot_20261201_01")
    parser.add_argument("--data-run-label", default="data_pilot_20261201_01")
    parser.add_argument("--init-adapter", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--grad-accumulation", type=int, default=8)
    parser.add_argument("--eval-budgets", nargs="+", type=int, default=[5, 7])
    parser.add_argument("--reshuffle-each-epoch", action="store_true")
    parser.add_argument("--no-quantize-frozen", action="store_true")
    parser.add_argument("--max-training-seconds", type=float, default=7200)
    parser.add_argument("--skip-native-gate", action="store_true")
    parser.add_argument("--stop-at-eos", action="store_true")
    parser.add_argument("--output-token-limit", type=int, default=0)
    parser.add_argument("--validation-anchors", type=int, default=32)
    parser.add_argument("--training-anchors", type=int, default=32)
    parser.add_argument("--train-selector", action="store_true")
    parser.add_argument("--selector-lr", type=float, default=1e-6)
    args = parser.parse_args()
    assert set(args.budgets) <= set(range(1, 8)) and set(args.eval_budgets) <= set(range(1, 8))
    assert args.grad_accumulation > 0 and args.samples > 0 and args.validation_samples > 0
    assert args.training_anchors > 0 and args.validation_anchors > 0
    run = ROOT / "report/klora/runs" / args.label
    run.mkdir(parents=True, exist_ok=False)
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.time()
        try:
            save(run / "status.json", {"state": "running", "phase": "waiting_data_and_native_validation", "pid": os.getpid(), "gpu": args.gpu})
            wait_ready(ROOT / "report/klora/runs" / args.data_run_label / "status.json", time.time() + 3600)
            if not args.skip_native_gate:
                wait_ready(ROOT / "report/klora/runs/native_export_retry_20261201_01/status.json", time.time() + 3600)
            manifest = uf.read_json(args.dataset / "manifest.json")
            assert manifest["complete"]
            train = [row for row in manifest["records"] if row["split"] == "train"][:args.samples]
            val = [row for row in manifest["records"] if row["split"] == "validation"][:args.validation_samples]
            assert len(train) == args.samples and len(val) == args.validation_samples
            assert not set(row["normalized_prompt_sha256"] for row in train) & set(row["normalized_prompt_sha256"] for row in val)
            for _ in range(30):
                fields = __import__("subprocess").check_output(
                    ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip().split(",")
                if int(fields[0]) <= 512 and int(fields[1]) == 0:
                    break
                time.sleep(2)
            with uf.reserve_gpu(argparse.Namespace(gpu=args.gpu, port=24990 + args.gpu)) as gpu:
                gpu_lease_started = time.time()
                import torch
                from safetensors.torch import load_file
                from transformers import AutoConfig
                from klora.training.lora import load_draft
                from klora.training.mxfp8_qat import inject_mxfp8_qat, load_adapter, export_mxfp8_qat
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
                torch.cuda.reset_peak_memory_stats()
                checkpoint = "/home/genai/models/Qwen3.8-27B-DFlash2"
                draft = load_draft(checkpoint, device="cuda")
                adapter_info = inject_mxfp8_qat(
                    draft, rank=args.rank, alpha=args.alpha, quantize_frozen=not args.no_quantize_frozen,
                    train_selector=args.train_selector,
                )
                adapter_info["initialization"] = load_adapter(draft, args.init_adapter)
                initial_adapter = {name: parameter.detach().clone() for name, parameter in draft.named_parameters()
                                   if parameter.requires_grad}
                target = "/home/model/Qwen3.8-27B-FP8"
                target_config = AutoConfig.from_pretrained(target, local_files_only=True)
                stop_ids = uf.read_json(Path(target) / "generation_config.json")["eos_token_id"]
                stop_ids = {stop_ids} if isinstance(stop_ids, int) else set(stop_ids)
                tables = DFlashTargetTablesConfig(
                    embedding_key="model.language_model.embed_tokens.weight", lm_head_key="lm_head.weight"
                ).build(target, config=target_config, device=torch.device("cuda"), dtype=torch.bfloat16)
                assert not tables.lm_head.weight.requires_grad and not tables.embed_tokens.weight.requires_grad

                def trainer(k, anchors=None):
                    anchors = args.training_anchors if anchors is None else anchors
                    draft.block_size = k + 1
                    draft.config.dflash_config["block_size"] = k + 1
                    return DiagnosticTrainer(
                        draft, tables.lm_head, tables.embed_tokens, 248070, block_size=k + 1,
                        attention_backend="sdpa", num_anchors=anchors, loss_decay_gamma=4.0,
                        selector_loss_weight=1.0, sliding_window=2048,
                    ).to("cuda")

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
                        first_eos = next((i for i, token in enumerate(row["output_tokens"]) if token in stop_ids), None)
                        if first_eos is not None:
                            mask[:, row["prompt_tokens"] + first_eos + 1:] = 0
                    assert mask.sum() >= max(32, max(args.eval_budgets + args.budgets) + 1) and ids.shape[1] <= 2048
                    return ids, hidden, mask

                def metrics(module, wrapper):
                    return {
                        "loss": float(module.loss.detach()), "base_loss": float(module.base_loss.detach()),
                        "selector_loss": float(module.selector_loss.detach()), "accept_len": float(module.accept_len),
                        "accuracy": float(module.accuracy), "candidate_recall": float(module.candidate_recall),
                        "prefix_survival": wrapper.prefix_survival.cpu().tolist(),
                    }

                def evaluate(label):
                    save(run / "status.json", {"state": "running", "phase": label, "pid": os.getpid(), "gpu": args.gpu})
                    result = {}
                    for k in args.eval_budgets:
                        wrapper = trainer(k, anchors=args.validation_anchors)
                        wrapper.eval()
                        values = []
                        with torch.no_grad():
                            for i, row in enumerate(val):
                                torch.manual_seed(7000 + i)
                                module = wrapper(*batch(row))
                                values.append(metrics(module, wrapper))
                        result[str(k)] = {key: sum(row[key] for row in values) / len(values)
                                          for key in ("loss", "base_loss", "selector_loss", "accept_len", "accuracy", "candidate_recall")}
                        result[str(k)]["prefix_survival"] = [sum(row["prefix_survival"][j] for row in values) / len(values)
                                                             for j in range(k)]
                    save(run / (label + ".json"), result)
                    print(label, {k: v["accept_len"] for k, v in result.items()}, flush=True)
                    return result

                config = {
                    "target": target, "draft_checkpoint": checkpoint, "budgets": args.budgets,
                    "budget_sampling": "random_uniform" if len(args.budgets) > 1 else "fixed",
                    "rank": args.rank, "alpha": args.alpha, "lr": args.lr,
                    "bf16_base_and_compute": True, "fp32_adapter_master_parameters": True,
                    "anchors_per_sample": args.training_anchors, "real_block_width": True, "context_kv_frozen": True,
                    "target_frozen": True, "samples": len(train), "validation_samples": len(val),
                    "epochs": args.epochs, "grad_accumulation": args.grad_accumulation,
                    "eval_budgets": args.eval_budgets, "reshuffle_each_epoch": args.reshuffle_each_epoch,
                    "stop_at_eos": args.stop_at_eos, "eos_token_ids": sorted(stop_ids),
                    "output_token_limit": args.output_token_limit,
                    "validation_anchors": args.validation_anchors,
                    "train_selector": args.train_selector, "selector_lr": args.selector_lr,
                    "presentations_per_epoch": sum(row.get("presentation_weight", 1) for row in train),
                    "adapter": adapter_info, "dataset": str(args.dataset),
                    "quantization": {
                        "mode": "native_matched_mxfp8_weight_qat", "weight_group_size": 32,
                        "weight_dtype": "float8_e4m3fn", "scale_dtype": "ue8m0",
                        "quantize_frozen": not args.no_quantize_frozen, "activation_qdq": False,
                        "native_activation_quantization_remains": True,
                        "native_parity": "mxfp8_qat_parity_20261203_01/native_parity.json",
                        "export": "raw_merged_bf16_then_native_vllm_mxfp8",
                    },
                    "source_sha256": {
                        "train_klora_qat.py": sha256(__file__),
                        "mxfp8.py": sha256(ROOT / "klora/training/mxfp8.py"),
                        "mxfp8_qat.py": sha256(ROOT / "klora/training/mxfp8_qat.py"),
                        "init_adapter": sha256(args.init_adapter),
                    },
                }
                save(run / "training_config.json", config)
                before = evaluate("validation_before")
                lora_parameters = [parameter for name, parameter in draft.named_parameters()
                                   if parameter.requires_grad and name.endswith(("lora_A", "lora_B"))]
                selector_parameters = [parameter for name, parameter in draft.named_parameters()
                                       if parameter.requires_grad and not name.endswith(("lora_A", "lora_B"))]
                parameter_groups = [{"params": lora_parameters, "lr": args.lr, "base_lr": args.lr, "weight_decay": 0.01}]
                if selector_parameters:
                    assert args.train_selector and args.selector_lr > 0
                    parameter_groups.append({"params": selector_parameters, "lr": args.selector_lr,
                                             "base_lr": args.selector_lr, "weight_decay": 0.0})
                optimizer = torch.optim.AdamW(parameter_groups, betas=(0.9, 0.95))
                rng = random.Random(126451)
                order = [row for row in train for _ in range(row.get("presentation_weight", 1))]
                rng.shuffle(order)
                gpu_started = time.time()
                optimizer.zero_grad(set_to_none=True)
                presentations = []
                for _ in range(args.epochs):
                    epoch_order = list(order)
                    if args.reshuffle_each_epoch:
                        rng.shuffle(epoch_order)
                    presentations.extend(epoch_order)
                total = len(presentations)
                updates = math.ceil(total / args.grad_accumulation)
                step = 0
                budgets_seen = {k: 0 for k in args.budgets}
                save(run / "status.json", {"state": "running", "phase": "training", "pid": os.getpid(), "gpu": args.gpu,
                                           "samples": len(train), "budgets": args.budgets})
                with (run / "loss.jsonl").open("a") as losslog:
                    for i, row in enumerate(presentations):
                        if time.time() - gpu_started > args.max_training_seconds:
                            raise TimeoutError("Training time guard exceeded")
                        k = rng.choice(args.budgets)
                        budgets_seen[k] += 1
                        wrapper = trainer(k)
                        wrapper.train()
                        ids, hidden, mask = batch(row)
                        module = wrapper(ids, hidden, mask)
                        assert torch.isfinite(module.loss).item()
                        group_size = min(args.grad_accumulation, total - (i // args.grad_accumulation) * args.grad_accumulation)
                        (module.loss / group_size).backward()
                        record = {"micro_step": i, "sample": row["id"], "k": k, "actual_width": k + 1,
                                  **metrics(module, wrapper)}
                        losslog.write(json.dumps(record) + "\n")
                        losslog.flush()
                        if (i + 1) % args.grad_accumulation == 0 or i + 1 == total:
                            parameters = [parameter for parameter in draft.parameters() if parameter.requires_grad]
                            assert all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in parameters)
                            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                            step += 1
                            lr_scale = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / updates))
                            for group in optimizer.param_groups:
                                group["lr"] = group["base_lr"] * lr_scale
                            save(run / "progress.json", {"micro_steps": i + 1, "optimizer_steps": step,
                                                         "grad_norm": float(grad_norm), "elapsed_seconds": time.time() - gpu_started})
                            if step % 10 == 0 or step == updates:
                                print("optimizer_step", step, "of", updates, "elapsed", time.time() - gpu_started, flush=True)
                adapter_delta = math.sqrt(sum(float((parameter.detach() - initial_adapter[name]).float().square().sum())
                                              for name, parameter in draft.named_parameters() if name in initial_adapter))
                assert adapter_delta > 0
                after = evaluate("validation_after")
                export = ROOT / "checkpoints/klora" / args.label / "merged"
                changed = export_mxfp8_qat(draft, checkpoint, export)
                result = {
                    "state": "completed", "export": str(export), "validation_before": before,
                    "validation_after": after, "optimizer_steps": step, "training_samples": len(train),
                    "budgets_seen": budgets_seen, "changed_weights": changed, "adapter_l2_delta": adapter_delta,
                    "gpu": gpu, "gpu_hours": (time.time() - gpu_lease_started) / 3600,
                    "training_elapsed_seconds": time.time() - gpu_started,
                    "total_elapsed_seconds": time.time() - started,
                    "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "native_merged_deployment_test": "pending",
                }
                save(run / "result.json", result)
                save(run / "status.json", {"state": "completed", "pid": os.getpid(), "exit_code": 0,
                                           "finished_at": time.time(), "export": str(export)})
                (run / "exit_code").write_text("0\n")
        except BaseException as error:
            save(run / "failure.json", {"error": repr(error), "traceback": traceback.format_exc()})
            save(run / "status.json", {"state": "failed", "exit_code": 1, "error": repr(error), "finished_at": time.time()})
            (run / "exit_code").write_text("1\n")
            raise


if __name__ == "__main__":
    main()
