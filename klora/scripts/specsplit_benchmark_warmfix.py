#!/usr/bin/env python3
"""Paired SpecSplit retest with fixed multi-pass warmup for cold JIT shapes.

Every unscored pass is retained. The number of passes is fixed before the run
and never depends on output text, EOS trajectory, throughput, or test score.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "klora/scripts"))
import unified_framework as uf
from static_cross_benchmark import MeasuredExperiment, counters


def save(run, name, value):
    uf.write_json(run / name, value)


def geo(values):
    return math.exp(sum(math.log(value) for value in values) / len(values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="specsplit_c16_warmfix_20261203_01")
    parser.add_argument("--gpu", type=int, required=True, choices=[0, 2, 3])
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--wait", default="specsplit_qat_r32_e8_20261203_01")
    parser.add_argument("--prewarm-cells", action="store_true")
    parser.add_argument("--warmup-passes", type=int, default=3,
                        help="Fixed number of retained unscored exact-cell passes before each scored cell")
    parser.add_argument("--jit-monitor-verbose", action="store_true")
    args = parser.parse_args()
    if args.prewarm_cells and args.warmup_passes < 1:
        raise ValueError("warmup-passes must be positive when prewarm-cells is enabled")
    if args.jit_monitor_verbose:
        original_config_command = uf.config_command

        def verbose_config_command(namespace, profile):
            return original_config_command(namespace, profile) + ["--jit-monitor-verbose"]

        uf.config_command = verbose_config_command
    run = ROOT / "report/klora/runs" / args.label
    run.mkdir(parents=True, exist_ok=False)
    started = time.time()

    class ExtendedExperiment(MeasuredExperiment):
        def measured_cell(self, directory, phase, concurrency, seed):
            # Bypass MeasuredExperiment's legacy C32=64 override: every disjoint
            # test shard has 48 candidates and every measured cell uses 30.
            original_warmup = uf.warmup
            snapshot = {}

            def warm(url):
                original_warmup(url)
                snapshot.update(counters(url))

            uf.warmup = warm
            try:
                speed = uf.Experiment.benchmark_cell(self, directory, phase, concurrency, seed)
                after = counters(self.url)
                delta = {key: after.get(key, 0) - snapshot.get(key, 0) for key in set(after) | set(snapshot)}
                rounds = delta.get("vllm:spec_decode_num_drafts_total", 0)
                accepted = delta.get("vllm:spec_decode_num_accepted_tokens_total", 0)
                drafted = delta.get("vllm:spec_decode_num_draft_tokens_total", 0)
                positions = {key.split(":")[-1]: value / rounds for key, value in delta.items()
                             if "per_pos_total:" in key} if rounds else {}
                uf.write_json(directory / (uf.cell_name(phase, concurrency, seed) + "-spec-metrics.json"), {
                    "counter_delta": delta, "draft_rounds": rounds,
                    "mean_acceptance_length_including_bonus": 1 + accepted / rounds if rounds else None,
                    "draft_acceptance_rate": accepted / drafted if drafted else None,
                    "prefix_survival": positions, "warmup_excluded": True,
                })
                return speed
            finally:
                uf.warmup = original_warmup

        def benchmark_cell(self, directory, phase, concurrency, seed, cell=None):
            assert phase == "holdout" and cell is None
            if args.prewarm_cells:
                warmroot = directory / "excluded_exact_cell_prewarm"
                warmroot.mkdir(exist_ok=True)
                for pass_index in range(args.warmup_passes):
                    warmdir = warmroot / f"pass-{pass_index + 1:02d}"
                    warmdir.mkdir(parents=True, exist_ok=True)
                    self.measured_cell(warmdir, phase, concurrency, seed)
            return self.measured_cell(directory, phase, concurrency, seed)

    try:
        save(run, "status.json", {"state": "running", "phase": "waiting_training", "pid": os.getpid(), "gpu": args.gpu})
        deadline = time.time() + 14400
        while time.time() < deadline:
            status_path = ROOT / "report/klora/runs" / args.wait / "status.json"
            if status_path.exists():
                status = uf.read_json(status_path)
                if status["state"] == "completed":
                    break
                if status["state"] == "failed":
                    raise RuntimeError(f"Training failed: {status}")
            time.sleep(10)
        else:
            raise TimeoutError(args.wait)
        selection = uf.read_json(args.selection)
        candidate_path = selection["selected_export"]
        assert Path(candidate_path, "model.safetensors").exists()
        dataset = ROOT / "data/klora/specbench_disjoint_20261203_01/test_question.jsonl"
        split_path = dataset.parent / "split.json"
        split = uf.read_json(split_path)
        assert len(split["split_question_ids"]["test"]) == 144
        config = copy.deepcopy(uf.read_json(ROOT / "config/unified_framework.json"))
        config["methods"]["dflash"]["reference"]["spec"]["model"] = "/home/genai/models/Qwen3.8-27B-DFlash2"
        # Initialization uses one concurrency so each of three seeds receives a
        # disjoint, category-stratified 48-prompt share of the 144 test rows.
        config["protocol"]["tuning_fraction"] = 0.0
        config["protocol"]["tuning_prompts"] = 0
        config["protocol"]["holdout_prompts"] = 30
        config["protocol"]["concurrencies"] = [1]
        namespace = argparse.Namespace(
            gpu=args.gpu, port=25000 + args.gpu, output=ROOT / "results/klora" / args.label,
            model="/home/model/Qwen3.8-27B-FP8", draft_model=None,
            vllm="/home/genai/.pixi/envs/default/bin/vllm", bench_deps="", method="dflash",
            dataset=dataset, workloads=None, skip_stress=True,
        )
        original_spec = {
            "method": "dflash", "model": "/home/genai/models/Qwen3.8-27B-DFlash2",
            "num_speculative_tokens": 7,
            "num_speculative_tokens_per_batch_size": [[1, 4, 7], [5, 8, 5], [9, 32, 7]],
            "quantization": "mxfp8",
        }
        candidate_spec = {**original_spec, "model": candidate_path}
        profiles = [
            {"profile": {"id": "original-before", "spec": original_spec}, "true_width": True},
            {"profile": {"id": "specsplit-qat", "spec": candidate_spec}, "true_width": True},
            {"profile": {"id": "original-after", "spec": original_spec}, "true_width": True},
        ]
        save(run, "evaluation_config.json", {
            "dataset": str(dataset), "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
            "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
            "selection": str(args.selection), "selection_sha256": hashlib.sha256(args.selection.read_bytes()).hexdigest(),
            "profiles": profiles, "holdout_prompts_per_cell": 30, "seeds": config["protocol"]["holdout_seeds"],
            "concurrencies": [1, 4, 8, 16, 32], "output_tokens": 128,
            "test_used_for_training_or_selection": False, "prewarm_cells": args.prewarm_cells,
            "warmup_passes_per_cell_before_scoring": args.warmup_passes,
            "warmup_pass_selection": "Fixed before the run; every pass retained; no output- or speed-dependent choice",
            "jit_monitor_verbose": args.jit_monitor_verbose,
            "diagnostic_retest_of_previous_test_cells": True,
            "new_independent_test": False,
        })
        with uf.reserve_gpu(namespace) as gpu:
            experiment = ExtendedExperiment(namespace, config, gpu)
            for seed in config["protocol"]["holdout_seeds"]:
                source = namespace.output / "workloads" / f"holdout-c1-s{seed}.jsonl"
                rows = [json.loads(line) for line in source.read_text().splitlines()]
                assert len(rows) == 48 and {row["question_id"] for row in rows} <= set(split["split_question_ids"]["test"])
                for concurrency in (4, 8, 16, 32):
                    destination = namespace.output / "workloads" / f"holdout-c{concurrency}-s{seed}.jsonl"
                    destination.write_text(source.read_text())
            experiment.protocol = copy.deepcopy(config["protocol"])
            experiment.protocol["concurrencies"] = [1, 4, 8, 16, 32]
            records = []
            for definition in profiles:
                if time.time() - started > 28800:
                    raise TimeoutError("Eight-hour job guard")
                profile = definition["profile"]
                experiment.env.update(
                    PYTHONPATH=str(ROOT / "klora/runtime/true_width_overlay"),
                    KLORA_DFLASH_AUDIT="1", KLORA_TRUE_WIDTH="1", KLORA_TRUE_WIDTH_BUDGETS="5,7",
                    KLORA_RUNTIME_AUDIT_PATH=str(run / (profile["id"] + "-audit")),
                )
                save(run, "status.json", {"state": "running", "phase": "holdout", "profile": profile["id"],
                                          "pid": os.getpid(), "gpu": args.gpu})
                samples = []
                stop = threading.Event()

                def sample_memory():
                    while not stop.is_set():
                        try:
                            samples.append(float(subprocess.check_output(
                                ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                text=True).strip()))
                        except Exception:
                            pass
                        stop.wait(5)

                thread = threading.Thread(target=sample_memory, daemon=True)
                thread.start()
                begin = time.time()
                try:
                    record = experiment.measure(profile, "holdout")
                except Exception as error:
                    record = {"profile": profile, "error": repr(error)}
                finally:
                    stop.set()
                    thread.join()
                records.append({**record, "true_width": True, "wall_seconds": time.time() - begin,
                                "peak_device_memory_mib": max(samples) if samples else None})
                save(run, "partial.json", records)
        if any("error" in record for record in records):
            raise RuntimeError("At least one serving profile failed")
        by_id = {record["profile"]["id"]: record for record in records}
        per_cell = {}
        for name, candidate_speed in by_id["specsplit-qat"]["speeds"].items():
            before = by_id["original-before"]["speeds"][name]
            after = by_id["original-after"]["speeds"][name]
            baseline = (before + after) / 2
            metrics = {}
            spec_metrics = {}
            outputs = {}
            for profile_id in by_id:
                path = namespace.output / "holdout" / profile_id / f"{name}-spec-metrics.json"
                spec_metrics[profile_id] = uf.read_json(path)
                metrics[profile_id] = spec_metrics[profile_id]["mean_acceptance_length_including_bonus"]
                benchmark_path = namespace.output / "holdout" / profile_id / f"{name}.json"
                benchmark = uf.read_json(benchmark_path)
                assert benchmark["completed"] == 30 and benchmark["failed"] == 0
                outputs[profile_id] = {
                    "texts": benchmark["generated_texts"],
                    "lengths": benchmark["output_lens"],
                    "tokens": benchmark["total_output_tokens"],
                }
            acceptance_baseline = (metrics["original-before"] + metrics["original-after"]) / 2
            candidate_texts = outputs["specsplit-qat"]["texts"]
            before_texts = outputs["original-before"]["texts"]
            after_texts = outputs["original-after"]["texts"]
            candidate_lengths = outputs["specsplit-qat"]["lengths"]
            exact_before = sum(a == b for a, b in zip(candidate_texts, before_texts))
            exact_after = sum(a == b for a, b in zip(candidate_texts, after_texts))
            exact_lengths_before = sum(a == b for a, b in zip(candidate_lengths, outputs["original-before"]["lengths"]))
            baseline_output_tokens = (outputs["original-before"]["tokens"] + outputs["original-after"]["tokens"]) / 2
            per_cell[name] = {
                "original_before_tps": before, "original_after_tps": after, "baseline_tps": baseline,
                "candidate_tps": candidate_speed, "candidate_over_original": candidate_speed / baseline,
                "original_after_over_before": after / before,
                "original_before_acceptance": metrics["original-before"],
                "original_after_acceptance": metrics["original-after"],
                "candidate_acceptance": metrics["specsplit-qat"],
                "candidate_acceptance_over_original": metrics["specsplit-qat"] / acceptance_baseline,
                "original_before_draft_tokens_per_round": (
                    spec_metrics["original-before"]["counter_delta"].get("vllm:spec_decode_num_draft_tokens_total", 0)
                    / spec_metrics["original-before"]["draft_rounds"]
                ),
                "original_after_draft_tokens_per_round": (
                    spec_metrics["original-after"]["counter_delta"].get("vllm:spec_decode_num_draft_tokens_total", 0)
                    / spec_metrics["original-after"]["draft_rounds"]
                ),
                "candidate_draft_tokens_per_round": (
                    spec_metrics["specsplit-qat"]["counter_delta"].get("vllm:spec_decode_num_draft_tokens_total", 0)
                    / spec_metrics["specsplit-qat"]["draft_rounds"]
                ),
                "original_before_output_tokens": outputs["original-before"]["tokens"],
                "original_after_output_tokens": outputs["original-after"]["tokens"],
                "candidate_output_tokens": outputs["specsplit-qat"]["tokens"],
                "candidate_output_token_ratio": outputs["specsplit-qat"]["tokens"] / baseline_output_tokens,
                "candidate_exact_text_matches_before": exact_before,
                "candidate_exact_text_matches_after": exact_after,
                "candidate_exact_text_fraction_before": exact_before / len(candidate_texts),
                "candidate_exact_text_fraction_after": exact_after / len(candidate_texts),
                "candidate_exact_output_length_fraction_before": exact_lengths_before / len(candidate_lengths),
                "original_after_exact_text_fraction_before": sum(
                    a == b for a, b in zip(before_texts, after_texts)
                ) / len(before_texts),
            }
        concurrency_scores = {}
        for concurrency in (1, 4, 8, 16, 32):
            cells = [value for key, value in per_cell.items() if f"-c{concurrency}-" in key]
            concurrency_scores[str(concurrency)] = {
                "throughput_ratio": geo([value["candidate_over_original"] for value in cells]),
                "acceptance_ratio": geo([value["candidate_acceptance_over_original"] for value in cells]),
            }
        main_cells = [value for key, value in per_cell.items() if any(f"-c{c}-" in key for c in (1, 4, 16))]
        analysis = {
            "baseline": "per-cell arithmetic mean of Original before and after",
            "per_cell": per_cell,
            "per_concurrency": concurrency_scores,
            "main_c1_c4_c16": {
                "cells": len(main_cells),
                "throughput_ratio": geo([value["candidate_over_original"] for value in main_cells]),
                "acceptance_ratio": geo([value["candidate_acceptance_over_original"] for value in main_cells]),
                "output_token_ratio": geo([value["candidate_output_token_ratio"] for value in main_cells]),
                "exact_text_fraction_vs_before": sum(
                    value["candidate_exact_text_matches_before"] for value in main_cells
                ) / (30 * len(main_cells)),
                "exact_text_fraction_vs_after": sum(
                    value["candidate_exact_text_matches_after"] for value in main_cells
                ) / (30 * len(main_cells)),
            },
            "all_cells_throughput_ratio": geo([value["candidate_over_original"] for value in per_cell.values()]),
            "baseline_drift_geomean": geo([value["original_after_over_before"] for value in per_cell.values()]),
            "meets_3_percent": geo([value["candidate_over_original"] for value in main_cells]) >= 1.03,
            "meets_5_percent": geo([value["candidate_over_original"] for value in main_cells]) >= 1.05,
        }
        save(run, "analysis.json", analysis)
        save(run, "result.json", {"records": records, "analysis": analysis, "phase": "prompt_disjoint_final_holdout",
                                  "selection": selection, "started_at": started, "finished_at": time.time()})
        save(run, "status.json", {"state": "completed", "exit_code": 0, "pid": os.getpid(),
                                  "started_at": started, "finished_at": time.time()})
        (run / "exit_code").write_text("0\n")
        print(json.dumps(analysis["main_c1_c4_c16"], indent=2), flush=True)
    except BaseException as error:
        save(run, "failure.json", {"error": repr(error), "traceback": traceback.format_exc()})
        save(run, "status.json", {"state": "failed", "exit_code": 1, "error": repr(error),
                                  "started_at": started, "finished_at": time.time()})
        (run / "exit_code").write_text("1\n")
        raise


if __name__ == "__main__":
    main()
