#!/usr/bin/env python3
"""Repeated fixed-K7 online LoRA tests and a common Original fixed-K7 baseline."""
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
import repeat_dynamic_lora_holdout as common

LABEL = "fixed7_lora_holdout_repeated_20261204_01"
RUN = ROOT / "report/klora/runs" / LABEL
OUT = ROOT / "results/klora" / LABEL
DYNAMIC_RUN = ROOT / "report/klora/runs" / common.LABEL
ROUNDS = 3
ROLES = ["original_fixed7", "shared_fixed7", "specialist_fixed7"]
ORDERS = {
    1: ["original_fixed7", "shared_fixed7", "specialist_fixed7"],
    2: ["shared_fixed7", "specialist_fixed7", "original_fixed7"],
    3: ["specialist_fixed7", "original_fixed7", "shared_fixed7"],
}
ORIGINAL = ROOT / "checkpoints/klora/original_exactwidth_k1_15_20261204_01/k7"
SHARED = ROOT / "checkpoints/klora/dynamic_shared_e2_20261204_01/fixed_k7"
SHARED_SOURCE = ROOT / "checkpoints/klora/dynamic_shared_e2_20261204_01/merged"
SPECIALIST = ROOT / "checkpoints/klora/dynamic_k7_specialist_e2_20261204_01/merged"
MODELS = {
    "original_fixed7": ORIGINAL,
    "shared_fixed7": SHARED,
    "specialist_fixed7": SPECIALIST,
}


def save(path, value):
    uf.write_json(path, value)


def profiles():
    result = {}
    for role, model in MODELS.items():
        config = uf.read_json(model / "config.json")
        assert config["dflash_config"]["block_size"] == 8, (role, config)
        result[role] = {
            "id": role,
            "spec": {
                "method": "dflash",
                "num_speculative_tokens": 7,
                "quantization": "mxfp8",
                "model": str(model),
            },
        }
    assert (SHARED / "model.safetensors").resolve() == (SHARED_SOURCE / "model.safetensors").resolve()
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
                    "seeds": common.SEEDS, "requests": common.REQUESTS,
                    "concurrencies": common.CONCURRENCIES,
                    "launch_order": ORDERS[round_index], "profiles": selected,
                    "fixed_k": 7, "native_query_width": 8,
                    "shared_source_weights": str(SHARED_SOURCE),
                    "shared_width_view_is_config_only": True,
                    "selection_or_training_changes_from_holdout": False,
                })
                experiment = common.prepare_experiment(args, config, gpu)
                rows = []
                for role in ORDERS[round_index]:
                    save(status_path, {"state": "running", "pid": os.getpid(), "round": round_index,
                                       "role": role, "physical_gpu_index": physical_gpu,
                                       "started_at": started})
                    for key in list(experiment.env):
                        if key.startswith((
                            "KLORA_SPECIALIST_", "KLORA_DYNAMIC_WEIGHT_BANKS",
                            "KLORA_BANK_", "KLORA_PARITY_",
                        )):
                            experiment.env.pop(key)
                    experiment.env.update(
                        PYTHONPATH=str(ROOT / "klora/runtime/true_width_overlay"),
                        KLORA_DFLASH_AUDIT="1", KLORA_TRUE_WIDTH="1",
                        KLORA_TRUE_WIDTH_BUDGETS="7",
                        KLORA_RUNTIME_AUDIT_PATH=str(worker_run / f"{role}-audit"),
                        KLORA_AUDIT_FLUSH_EVERY="512",
                    )
                    record = experiment.measure(selected[role], "holdout")
                    row = {"round": round_index, "role": role, **record,
                           "acceptance": common.acceptance(experiment, role)}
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


def validate_runtime_audits():
    summary = {}
    for round_index in range(1, ROUNDS + 1):
        for role in ROLES:
            directory = RUN / f"round{round_index}"
            records = []
            for path in sorted(directory.glob(f"{role}-audit-*.json")):
                records.extend(json.loads(path.read_text()))
            assert len(records) == 1, (round_index, role, len(records))
            record = records[0]
            assert record["true_width"] is True and record["maximum_budget"] == 7
            assert set(record["captures"]) == {"7"}
            capture = record["captures"]["7"]
            assert capture["query_width"] == 8 and capture["graphs"] > 0
            propose_calls = 0
            for key, count in record.get("runtime", {}).items():
                fields = dict(field.split("=", 1) for field in key.split(","))
                requested = int(fields["requested"])
                if requested == 0:
                    continue
                assert requested == 7 and int(fields["width"]) == 8, (round_index, role, key)
                propose_calls += count
            assert propose_calls > 0
            summary[f"round{round_index}/{role}"] = {
                "fixed_k": 7, "query_width": 8, "propose_calls": propose_calls,
                "native_width_verified": True,
            }
    return summary


def throughput_by_role(lookup):
    result = {}
    for role in ROLES:
        result[role] = {}
        for concurrency in common.CONCURRENCIES:
            values = [
                lookup[(round_index, role)]["speeds"][uf.cell_name("holdout", concurrency, seed)]
                for round_index in range(1, ROUNDS + 1) for seed in common.SEEDS
            ]
            result[role][str(concurrency)] = {
                "geometric_mean_tps": float(np.exp(np.mean(np.log(values)))),
                "arithmetic_mean_tps": float(np.mean(values)),
                "minimum_tps": float(np.min(values)),
                "maximum_tps": float(np.max(values)),
            }
    return result


def build_pairs(candidate_lookup, candidate, baseline_lookup, baseline):
    pairs = []
    for round_index in range(1, ROUNDS + 1):
        for seed in common.SEEDS:
            ratios = {}
            for concurrency in common.CONCURRENCIES:
                key = uf.cell_name("holdout", concurrency, seed)
                ratios[str(concurrency)] = (
                    candidate_lookup[(round_index, candidate)]["speeds"][key]
                    / baseline_lookup[(round_index, baseline)]["speeds"][key]
                )
            pairs.append({
                "round": round_index, "seed": seed, "ratios": ratios,
                "five_cell_geomean_ratio": math.exp(
                    sum(math.log(value) for value in ratios.values()) / len(ratios)
                ),
            })
    assert len(pairs) == 9
    return pairs


def summarize_pairs(pairs, indices):
    return {
        "per_cell": {
            str(concurrency): common.summarize(
                [pair["ratios"][str(concurrency)] for pair in pairs], indices,
            )
            for concurrency in common.CONCURRENCIES
        },
        "overall": common.summarize([pair["five_cell_geomean_ratio"] for pair in pairs], indices),
        "per_round_geometric_gain": {
            str(round_index): float(np.exp(np.mean(np.log([
                pair["five_cell_geomean_ratio"] for pair in pairs
                if pair["round"] == round_index
            ]))) - 1)
            for round_index in range(1, ROUNDS + 1)
        },
    }


def analyze():
    rows = []
    for round_index in range(1, ROUNDS + 1):
        result = uf.read_json(RUN / f"round{round_index}/result.json")
        assert result["launch_order"] == ORDERS[round_index]
        rows.extend(result["rows"])
    assert len(rows) == ROUNDS * len(ROLES)
    assert all(len(row["speeds"]) == len(common.SEEDS) * len(common.CONCURRENCIES) for row in rows)
    assert sum(len(row["speeds"]) for row in rows) == 135
    lookup = {(row["round"], row["role"]): row for row in rows}
    indices = np.random.default_rng(20261204).integers(0, 9, size=(20000, 9))
    pair_dump = {}
    comparisons = {}
    for name, candidate, baseline in (
        ("shared_over_original_fixed7", "shared_fixed7", "original_fixed7"),
        ("specialist_over_original_fixed7", "specialist_fixed7", "original_fixed7"),
        ("specialist_over_shared_fixed7", "specialist_fixed7", "shared_fixed7"),
    ):
        pairs = build_pairs(lookup, candidate, lookup, baseline)
        pair_dump[name] = pairs
        comparisons[name] = {
            "candidate": candidate, "baseline": baseline,
            **summarize_pairs(pairs, indices),
        }
        acceptance_by_cell = {}
        for concurrency in common.CONCURRENCIES:
            differences = []
            for pair in pairs:
                key = uf.cell_name("holdout", concurrency, pair["seed"])
                differences.append(
                    lookup[(pair["round"], candidate)]["acceptance"][key][
                        "mean_acceptance_length_including_bonus"
                    ] - lookup[(pair["round"], baseline)]["acceptance"][key][
                        "mean_acceptance_length_including_bonus"
                    ]
                )
            acceptance_by_cell[str(concurrency)] = common.summarize_difference(differences, indices)
        comparisons[name]["acceptance_length_by_cell"] = acceptance_by_cell

    dynamic = uf.read_json(DYNAMIC_RUN / "result.json")
    assert dynamic["label"] == common.LABEL and dynamic["online_cell_count"] == 135
    dynamic_lookup = {(row["round"], row["role"]): row for row in dynamic["rows"]}
    for round_index in range(1, ROUNDS + 1):
        fixed_launch = uf.read_json(RUN / f"round{round_index}/launch.json")
        dynamic_launch = uf.read_json(DYNAMIC_RUN / f"round{round_index}/launch.json")
        assert fixed_launch["gpu"]["uuid"] == dynamic_launch["gpu"]["uuid"], (
            round_index, fixed_launch["gpu"], dynamic_launch["gpu"],
        )
    common_pair_dump = {}
    common_methods = {}
    for source_name, source, role in (
        ("original_dynamic", dynamic_lookup, "original_dynamic"),
        ("shared_fixed7", lookup, "shared_fixed7"),
        ("specialist_fixed7", lookup, "specialist_fixed7"),
        ("shared_dynamic", dynamic_lookup, "shared_dynamic"),
        ("specialist_dynamic", dynamic_lookup, "specialist_dynamic"),
    ):
        pairs = build_pairs(source, role, lookup, "original_fixed7")
        common_pair_dump[source_name] = pairs
        common_methods[source_name] = summarize_pairs(pairs, indices)

    result = {
        "label": LABEL, "rounds": ROUNDS, "seeds": common.SEEDS,
        "requests": common.REQUESTS, "concurrencies": common.CONCURRENCIES,
        "roles": ROLES, "rows": rows, "online_cell_count": 135,
        "throughput_tps_by_role": throughput_by_role(lookup),
        "runtime_audit": validate_runtime_audits(),
        "paired_results": pair_dump, "comparisons": comparisons,
        "common_fixed7_baseline": {
            "baseline": "original_fixed7", "dynamic_source_label": common.LABEL,
            "same_physical_gpu_by_round": True,
            "pairing": "same round and seed against Original fixed K7; fixed and dynamic service experiments use the same physical GPU",
            "paired_results": common_pair_dump, "methods": common_methods,
        },
        "bootstrap": {"iterations": 20000, "seed": 20261204,
                      "unit": "one round-seed pair; common indices across cells and comparisons"},
        "selection_or_training_changes_from_holdout": False,
    }
    save(RUN / "result.json", result)
    save(RUN / "status.json", {"state": "completed", "exit_code": 0,
                               "finished_at": time.time(), "rounds": ROUNDS})
    (RUN / "exit_code").write_text("0\n")
    for name, comparison in comparisons.items():
        overall = comparison["overall"]
        print(name, f"{overall['geometric_gain']:+.4%}", overall["paired_bootstrap_ci95"], flush=True)
    for name, comparison in common_methods.items():
        overall = comparison["overall"]
        print("common_baseline/" + name, f"{overall['geometric_gain']:+.4%}",
              overall["paired_bootstrap_ci95"], flush=True)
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
        worker(args.round, args.gpu, args.port or (24980 + args.round))


if __name__ == "__main__":
    main()
