#!/usr/bin/env python3
"""Small native-online smoke for the unified per-K weight-bank path."""
import argparse
import copy
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "klora/scripts"))
import unified_framework as uf
import repeat_dynamic_lora_holdout as repeated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=repeated.ROLES, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--gpu", type=int, choices=[0, 2, 3], required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    run = ROOT / "report/klora/runs" / args.label
    out = ROOT / "results/klora" / args.label
    run.mkdir(parents=True, exist_ok=False)
    concurrencies = [1, 4, 32]
    started = time.time()
    try:
        selected = repeated.profiles()
        profile = copy.deepcopy(selected[args.role])
        if args.role == "original_dynamic":
            banks = {k: profile["spec"]["model"] for k in (3, 7, 8)}
        elif args.role == "shared_dynamic":
            banks = {k: str(repeated.SHARED) for k in (3, 7, 8)}
        else:
            banks = {str(k): str(v) for k, v in repeated.SPECIALISTS.items()}
        config = copy.deepcopy(uf.read_json(ROOT / "config/unified_framework.json"))
        config["protocol"]["holdout_seeds"] = [423]
        namespace = argparse.Namespace(
            gpu=args.gpu, port=args.port, output=out,
            model="/home/model/Qwen3.8-27B-FP8", draft_model=None,
            vllm="/home/genai/.pixi/envs/default/bin/vllm", bench_deps="",
            method="dflash", dataset=ROOT / "data/spec_bench/question.jsonl",
            workloads=None, skip_stress=True,
        )
        uf.write_json(run / "status.json", {"state": "running", "pid": os.getpid()})
        with uf.reserve_gpu(namespace) as gpu:
            uf.write_json(run / "launch.json", {
                "label": args.label, "role": args.role, "gpu": gpu,
                "port": args.port, "seeds": [423], "concurrencies": concurrencies,
                "profile": profile, "weight_banks": banks,
                "mechanism": "resident_native_model_per_k_with_per_k_capture_and_weight_audits",
            })
            experiment = repeated.prepare_experiment(namespace, config, gpu)
            experiment.protocol["concurrencies"] = concurrencies
            experiment.env.update(
                PYTHONPATH=str(ROOT / "klora/runtime/dynamic_weight_bank_overlay"),
                KLORA_DFLASH_AUDIT="1", KLORA_TRUE_WIDTH="1",
                KLORA_TRUE_WIDTH_BUDGETS="3,7,8",
                KLORA_DYNAMIC_WEIGHT_BANKS=json.dumps(banks, separators=(",", ":")),
                KLORA_BANK_COMPILE_CACHE_ROOT=str(out / "compile-cache"),
                KLORA_RUNTIME_AUDIT_PATH=str(run / "audit"),
                KLORA_AUDIT_FLUSH_EVERY="128",
            )
            record = experiment.measure(profile, "holdout")
            acceptance = {}
            for concurrency in concurrencies:
                key = uf.cell_name("holdout", concurrency, 423)
                metrics = uf.read_json(
                    experiment.out / "holdout" / args.role / f"{key}-spec-metrics.json"
                )
                acceptance[key] = {
                    name: metrics[name]
                    for name in (
                        "draft_rounds", "mean_acceptance_length_including_bonus",
                        "draft_acceptance_rate", "prefix_survival",
                    )
                }
            uf.write_json(run / "result.json", {
                "label": args.label, "role": args.role, "record": record,
                "acceptance": acceptance, "elapsed_seconds": time.time() - started,
            })
        uf.write_json(run / "status.json", {
            "state": "completed", "exit_code": 0, "pid": os.getpid(),
            "elapsed_seconds": time.time() - started,
        })
        (run / "exit_code").write_text("0\n")
    except BaseException as error:
        uf.write_json(run / "failure.json", {
            "error": repr(error), "traceback": traceback.format_exc(),
        })
        uf.write_json(run / "status.json", {
            "state": "failed", "exit_code": 1, "pid": os.getpid(), "error": repr(error),
        })
        (run / "exit_code").write_text("1\n")
        raise


if __name__ == "__main__":
    main()
