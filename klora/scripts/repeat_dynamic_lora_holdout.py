#!/usr/bin/env python3
"""Paired online holdout tests for frozen dynamic K with shared/specialist LoRA."""
import argparse
import copy
import fcntl
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "klora/scripts"))
import unified_framework as uf
from static_cross_benchmark import MeasuredExperiment

LABEL = "dynamic_lora_holdout_repeated_20261204_01"
RUN = ROOT / "report/klora/runs" / LABEL
OUT = ROOT / "results/klora" / LABEL
CONFIRM = ROOT / "report/klora/runs/original_dynamic_k_confirm_20261204_01/result.json"
CONCURRENCIES = [1, 4, 8, 16, 32]
SEEDS = [423, 557, 691]
REQUESTS = {1: 30, 4: 30, 8: 64, 16: 30, 32: 64}
ROUNDS = 3
ROLES = ["original_dynamic", "shared_dynamic", "specialist_dynamic"]
ORDERS = {
    1: ["original_dynamic", "shared_dynamic", "specialist_dynamic"],
    2: ["shared_dynamic", "specialist_dynamic", "original_dynamic"],
    3: ["specialist_dynamic", "original_dynamic", "shared_dynamic"],
}
MODEL_ROOT = ROOT / "checkpoints/klora"
SHARED = MODEL_ROOT / "dynamic_shared_e2_20261204_01/merged"
SPECIALISTS = {
    3: MODEL_ROOT / "dynamic_k3_specialist_e2_20261204_01/merged",
    7: MODEL_ROOT / "dynamic_k7_specialist_e2_20261204_01/merged",
    8: MODEL_ROOT / "dynamic_k8_specialist_e2_20261204_01/merged",
}


def save(path, value):
    uf.write_json(path, value)


class HoldoutExperiment(MeasuredExperiment):
    def benchmark_cell(self, directory, phase, concurrency, seed, cell=None):
        assert phase == "holdout" and cell is None and seed in SEEDS
        previous = self.protocol["holdout_prompts"]
        self.protocol["holdout_prompts"] = REQUESTS[concurrency]
        try:
            return super().benchmark_cell(directory, phase, concurrency, seed, cell)
        finally:
            self.protocol["holdout_prompts"] = previous


def prepare_experiment(args, config, gpu):
    experiment = HoldoutExperiment(args, config, gpu)
    for concurrency in (8, 32):
        protocol = copy.deepcopy(config["protocol"])
        protocol["concurrencies"] = [concurrency]
        protocol["holdout_prompts"] = 64
        temporary = args.output / f"extra_c{concurrency}_workloads"
        uf.write_workloads(temporary, args.dataset, protocol)
        for seed in config["protocol"]["holdout_seeds"]:
            name = uf.cell_name("holdout", concurrency, seed) + ".jsonl"
            source = temporary / name
            destination = experiment.out / "workloads" / name
            text = source.read_text()
            if destination.exists():
                assert destination.read_text() == text
            else:
                destination.write_text(text)
    experiment.protocol = copy.deepcopy(config["protocol"])
    experiment.protocol["concurrencies"] = CONCURRENCIES
    return experiment


def profiles():
    dynamic = copy.deepcopy(uf.read_json(CONFIRM)["selected_dynamic_profile"])
    assert dynamic["spec"]["num_speculative_tokens_per_batch_size"] == [
        [1, 1, 8], [2, 4, 7], [5, 8, 8], [9, 16, 7], [17, 32, 3],
    ]
    result = {}
    for role in ROLES:
        profile = copy.deepcopy(dynamic)
        profile["id"] = role
        result[role] = profile
    result["shared_dynamic"]["spec"]["model"] = str(SHARED)
    result["specialist_dynamic"]["spec"]["model"] = str(SPECIALISTS[8])
    return result


def acceptance(experiment, role):
    result = {}
    directory = experiment.out / "holdout" / role
    for seed in experiment.protocol["holdout_seeds"]:
        for concurrency in CONCURRENCIES:
            key = uf.cell_name("holdout", concurrency, seed)
            metrics = uf.read_json(directory / f"{key}-spec-metrics.json")
            result[key] = {
                name: metrics[name]
                for name in (
                    "draft_rounds", "mean_acceptance_length_including_bonus",
                    "draft_acceptance_rate", "prefix_survival",
                )
            }
    return result


def worker(round_index, physical_gpu, port):
    started = time.time()
    worker_run = RUN / f"round{round_index}"
    worker_out = OUT / f"round{round_index}"
    RUN.mkdir(parents=True, exist_ok=True)
    worker_run.mkdir(parents=True, exist_ok=True)
    with (worker_run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_path = worker_run / "status.json"
        if status_path.exists() and uf.read_json(status_path).get("state") == "completed":
            print("Already completed; refusing duplicate launch", flush=True)
            return
        save(status_path, {"state": "running", "pid": os.getpid(), "round": round_index,
                           "physical_gpu_index": physical_gpu, "started_at": started})
        try:
            selected = profiles()
            assert SHARED.is_dir() and all(path.is_dir() for path in SPECIALISTS.values())
            config = copy.deepcopy(uf.read_json(ROOT / "config/unified_framework.json"))
            args = argparse.Namespace(
                gpu=physical_gpu, port=port, output=worker_out,
                model="/home/model/Qwen3.8-27B-FP8", draft_model=None,
                vllm="/home/genai/.pixi/envs/default/bin/vllm", bench_deps="",
                method="dflash", dataset=ROOT / "data/spec_bench/question.jsonl",
                workloads=None, skip_stress=True,
            )
            with uf.reserve_gpu(args) as gpu:
                save(worker_run / "launch.json", {
                    "label": LABEL, "pid": os.getpid(), "round": round_index,
                    "physical_gpu_index": physical_gpu, "gpu": gpu, "port": port,
                    "seeds": SEEDS, "requests": REQUESTS, "concurrencies": CONCURRENCIES,
                    "launch_order": ORDERS[round_index], "profiles": selected,
                    "shared_model": str(SHARED),
                    "specialist_models": {str(k): str(v) for k, v in SPECIALISTS.items()},
                    "dynamic_table_frozen": True,
                    "selection_or_training_changes_from_holdout": False,
                    "comparison_baseline": "Original weights with the same frozen dynamic table",
                    "mechanism_for_all_roles": "resident native model per K with per-K capture and weight audits",
                    "weight_banks": {
                        "original_dynamic": "same Original checkpoint for K3/K7/K8",
                        "shared_dynamic": "same shared-LoRA checkpoint for K3/K7/K8",
                        "specialist_dynamic": {str(k): str(v) for k, v in SPECIALISTS.items()},
                    },
                })
                experiment = prepare_experiment(args, config, gpu)
                rows = []
                for role in ORDERS[round_index]:
                    save(status_path, {"state": "running", "pid": os.getpid(), "round": round_index,
                                       "role": role, "physical_gpu_index": physical_gpu,
                                       "started_at": started})
                    for key in list(experiment.env):
                        if key.startswith(("KLORA_SPECIALIST_", "KLORA_DYNAMIC_WEIGHT_BANKS", "KLORA_BANK_", "KLORA_PARITY_")):
                            experiment.env.pop(key)
                    if role == "original_dynamic":
                        banks = {
                            k: selected["original_dynamic"]["spec"]["model"]
                            for k in (3, 7, 8)
                        }
                    elif role == "shared_dynamic":
                        banks = {k: str(SHARED) for k in (3, 7, 8)}
                    else:
                        banks = {str(k): str(v) for k, v in SPECIALISTS.items()}
                    overlay = ROOT / "klora/runtime/dynamic_weight_bank_overlay"
                    experiment.env.update(
                        PYTHONPATH=str(overlay), KLORA_DFLASH_AUDIT="1", KLORA_TRUE_WIDTH="1",
                        KLORA_TRUE_WIDTH_BUDGETS="3,7,8",
                        KLORA_DYNAMIC_WEIGHT_BANKS=json.dumps(banks, separators=(",", ":")),
                        KLORA_BANK_COMPILE_CACHE_ROOT=str(
                            worker_out / "compile-cache" / role
                        ),
                        KLORA_RUNTIME_AUDIT_PATH=str(worker_run / f"{role}-audit"),
                        KLORA_AUDIT_FLUSH_EVERY="512",
                    )
                    record = experiment.measure(selected[role], "holdout")
                    row = {"round": round_index, "role": role, **record,
                           "acceptance": acceptance(experiment, role)}
                    rows.append(row)
                    save(worker_run / "partial.json", rows)
                save(worker_run / "result.json", {
                    "label": LABEL, "round": round_index, "rows": rows,
                    "launch_order": ORDERS[round_index], "gpu": gpu,
                    "elapsed_seconds": time.time() - started,
                })
            save(status_path, {"state": "completed", "exit_code": 0, "pid": os.getpid(),
                               "round": round_index, "finished_at": time.time(),
                               "elapsed_seconds": time.time() - started})
            (worker_run / "exit_code").write_text("0\n")
        except BaseException as error:
            save(worker_run / "failure.json", {"error": repr(error), "traceback": traceback.format_exc()})
            save(status_path, {"state": "failed", "exit_code": 1, "pid": os.getpid(),
                               "round": round_index, "error": repr(error), "finished_at": time.time()})
            (worker_run / "exit_code").write_text("1\n")
            raise


def summarize(values, indices):
    values = np.asarray(values, dtype=float)
    logs = np.log(values)
    samples = logs[indices].mean(axis=1)
    return {
        "pairs": len(values),
        "geometric_gain": float(np.exp(logs.mean()) - 1),
        "paired_bootstrap_ci95": [float(x) for x in np.exp(np.percentile(samples, [2.5, 97.5])) - 1],
        "arithmetic_mean_gain": float(values.mean() - 1),
        "minimum_gain": float(values.min() - 1),
        "maximum_gain": float(values.max() - 1),
    }


def summarize_difference(values, indices):
    values = np.asarray(values, dtype=float)
    samples = values[indices].mean(axis=1)
    return {
        "pairs": len(values),
        "mean_difference": float(values.mean()),
        "paired_bootstrap_ci95": [float(x) for x in np.percentile(samples, [2.5, 97.5])],
        "minimum_difference": float(values.min()),
        "maximum_difference": float(values.max()),
    }


def validate_runtime_audits():
    selected = profiles()
    expected_paths = {
        "original_dynamic": {
            str(k): selected["original_dynamic"]["spec"]["model"] for k in (3, 7, 8)
        },
        "shared_dynamic": {str(k): str(SHARED) for k in (3, 7, 8)},
        "specialist_dynamic": {str(k): str(path) for k, path in SPECIALISTS.items()},
    }
    summary = {}
    for round_index in range(1, ROUNDS + 1):
        for role in ROLES:
            directory = RUN / f"round{round_index}"
            records = []
            for path in sorted(directory.glob(f"{role}-audit-*.json")):
                records.extend(json.loads(path.read_text()))
            matches = [record for record in records if "weight_bank_config" in record]
            assert len(matches) == 1, (round_index, role, len(matches))
            record = matches[0]
            config = record["weight_bank_config"]
            assert config["frozen_context_tensors_equal"]
            assert config["live_kv_projection_checks"] == 15
            assert config["attention_and_kv_cache_shared"]
            actual_paths = {k: value["path"] for k, value in config["banks"].items()}
            assert actual_paths == expected_paths[role], (round_index, role, actual_paths)
            captures = record["captures"]
            assert set(captures) == {"3", "7", "8"}
            kv = []
            for k, capture in captures.items():
                assert capture["weight_bank"] == int(k)
                assert capture["query_width"] == int(k) + 1
                assert capture["graphs"] > 0
                kv.append(capture["kv_cache_ptrs"])
            assert all(pointers == kv[0] and pointers for pointers in kv)
            propose_calls = {str(k): 0 for k in (3, 7, 8)}
            for key, count in record.get("runtime", {}).items():
                fields = dict(field.split("=", 1) for field in key.split(","))
                requested = int(fields["requested"])
                if requested == 0:
                    continue
                assert requested in (3, 7, 8)
                assert int(fields["bank"]) == requested, (round_index, role, key)
                assert int(fields["width"]) == requested + 1, (round_index, role, key)
                propose_calls[str(requested)] += count
            assert sum(propose_calls.values()) > 0
            summary[f"round{round_index}/{role}"] = {
                "propose_calls_by_bank": propose_calls,
                "requested_k_matches_weight_bank_and_width": True,
                "shared_kv_across_captures": True,
                "frozen_context_and_live_kv_equal": True,
            }
    return summary


def analyze():
    rows = []
    for round_index in range(1, ROUNDS + 1):
        result = uf.read_json(RUN / f"round{round_index}/result.json")
        assert result["launch_order"] == ORDERS[round_index]
        rows.extend(result["rows"])
    assert len(rows) == ROUNDS * len(ROLES)
    assert all(len(row["speeds"]) == len(SEEDS) * len(CONCURRENCIES) for row in rows)
    assert sum(len(row["speeds"]) for row in rows) == 135
    lookup = {(row["round"], row["role"]): row for row in rows}
    throughput = {}
    for role in ROLES:
        throughput[role] = {}
        for concurrency in CONCURRENCIES:
            values = []
            for round_index in range(1, ROUNDS + 1):
                for seed in SEEDS:
                    key = uf.cell_name("holdout", concurrency, seed)
                    values.append(lookup[(round_index, role)]["speeds"][key])
            throughput[role][str(concurrency)] = {
                "geometric_mean_tps": float(np.exp(np.mean(np.log(values)))),
                "arithmetic_mean_tps": float(np.mean(values)),
                "minimum_tps": float(np.min(values)),
                "maximum_tps": float(np.max(values)),
            }
    runtime_audit = validate_runtime_audits()
    comparisons = {}
    pair_dump = {}
    rng = np.random.default_rng(20261204)
    indices = rng.integers(0, 9, size=(20000, 9))
    for name, candidate, baseline in (
        ("shared_over_original_dynamic", "shared_dynamic", "original_dynamic"),
        ("specialist_over_original_dynamic", "specialist_dynamic", "original_dynamic"),
        ("specialist_over_shared_dynamic", "specialist_dynamic", "shared_dynamic"),
    ):
        pairs = []
        for round_index in range(1, ROUNDS + 1):
            for seed in SEEDS:
                ratios = {}
                for concurrency in CONCURRENCIES:
                    key = uf.cell_name("holdout", concurrency, seed)
                    ratios[str(concurrency)] = (
                        lookup[(round_index, candidate)]["speeds"][key]
                        / lookup[(round_index, baseline)]["speeds"][key]
                    )
                pairs.append({
                    "round": round_index, "seed": seed, "ratios": ratios,
                    "five_cell_geomean_ratio": math.exp(
                        sum(math.log(value) for value in ratios.values()) / len(ratios)
                    ),
                })
        assert len(pairs) == 9
        comparisons[name] = {
            "candidate": candidate, "baseline": baseline,
            "per_cell": {
                str(concurrency): summarize(
                    [pair["ratios"][str(concurrency)] for pair in pairs], indices,
                )
                for concurrency in CONCURRENCIES
            },
            "overall": summarize([pair["five_cell_geomean_ratio"] for pair in pairs], indices),
            "per_round_geometric_gain": {
                str(round_index): float(np.exp(np.mean(np.log([
                    pair["five_cell_geomean_ratio"] for pair in pairs
                    if pair["round"] == round_index
                ]))) - 1)
                for round_index in range(1, ROUNDS + 1)
            },
        }
        acceptance_by_cell = {}
        for concurrency in CONCURRENCIES:
            candidate_values = []
            baseline_values = []
            for pair in pairs:
                key = uf.cell_name("holdout", concurrency, pair["seed"])
                candidate_values.append(
                    lookup[(pair["round"], candidate)]["acceptance"][key][
                        "mean_acceptance_length_including_bonus"
                    ]
                )
                baseline_values.append(
                    lookup[(pair["round"], baseline)]["acceptance"][key][
                        "mean_acceptance_length_including_bonus"
                    ]
                )
            acceptance_by_cell[str(concurrency)] = {
                "candidate_mean": float(np.mean(candidate_values)),
                "baseline_mean": float(np.mean(baseline_values)),
                "paired_difference": summarize_difference(
                    np.asarray(candidate_values) - np.asarray(baseline_values), indices,
                ),
            }
        comparisons[name]["acceptance_length_by_cell"] = acceptance_by_cell
        pair_dump[name] = pairs
    result = {
        "label": LABEL, "rounds": ROUNDS, "seeds": SEEDS, "requests": REQUESTS,
        "concurrencies": CONCURRENCIES, "roles": ROLES, "rows": rows,
        "online_cell_count": 135,
        "throughput_tps_by_role": throughput,
        "runtime_audit": runtime_audit,
        "paired_results": pair_dump, "comparisons": comparisons,
        "bootstrap": {"iterations": 20000, "seed": 20261204,
                      "unit": "one round-seed pair; common indices across cells and comparisons"},
        "dynamic_table_frozen": True,
        "selection_or_training_changes_from_holdout": False,
    }
    save(RUN / "result.json", result)
    save(RUN / "status.json", {"state": "completed", "exit_code": 0,
                               "finished_at": time.time(), "rounds": ROUNDS})
    (RUN / "exit_code").write_text("0\n")
    for name, comparison in comparisons.items():
        overall = comparison["overall"]
        print(name, f"{overall['geometric_gain']:+.4%}", overall["paired_bootstrap_ci95"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, choices=[0, 2, 3])
    parser.add_argument("--round", type=int, choices=[1, 2, 3])
    parser.add_argument("--port", type=int)
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    if args.analyze:
        assert args.gpu is None and args.round is None and args.port is None
        analyze()
    else:
        assert args.gpu is not None and args.round is not None
        worker(args.round, args.gpu, args.port or (24990 + args.round))


if __name__ == "__main__":
    main()
