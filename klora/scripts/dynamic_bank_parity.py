#!/usr/bin/env python3
"""Native fixed-K versus resident-bank forced-K draft parity and K switching."""
import argparse
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "src"))
import unified_framework as uf

SPECIALISTS = {
    3: ROOT / "checkpoints/klora/dynamic_k3_specialist_e2_20261204_01/merged",
    7: ROOT / "checkpoints/klora/dynamic_k7_specialist_e2_20261204_01/merged",
    8: ROOT / "checkpoints/klora/dynamic_k8_specialist_e2_20261204_01/merged",
}


def save(path, value):
    uf.write_json(path, value)


def audit_records(directory):
    records = []
    for path in directory.glob("audit-*.json"):
        records.extend(json.loads(path.read_text()))
    assert records, directory
    return records


def parity_record(directory, k):
    record = next(record for record in audit_records(directory) if "draft_parity" in record)
    assert set(record["draft_parity"]) == {str(k)}, record["draft_parity"].keys()
    return record, record["draft_parity"][str(k)]


def canonical(parity):
    k = parity["requested"]
    n = parity["active"]
    result = {}
    for row in range(n):
        positions = tuple(parity["positions"][row * k : (row + 1) * k])
        assert len(positions) == k
        assert positions not in result, "Distinct prompt lengths are required for alignment"
        result[positions] = {
            "tokens": parity["tokens"][row],
            "candidate_ids": parity["candidate_ids"][row],
            "candidate_scores": parity["candidate_scores"][row],
        }
    assert len(result) == n
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="dynamic_bank_parity_20261204_01")
    parser.add_argument("--gpu", type=int, choices=[0, 2, 3], default=0)
    parser.add_argument("--port", type=int, default=24993)
    args = parser.parse_args()
    run = ROOT / "report/klora/runs" / args.label
    run.mkdir(parents=True, exist_ok=False)
    save(run / "status.json", {"state": "running", "pid": os.getpid()})
    try:
        checks = {}
        for k in (3, 7, 8):
            for kind in ("native", "bank"):
                name = f"{kind}-k{k}"
                directory = run / name
                env = os.environ.copy()
                env.update(
                    CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE="1",
                    VLLM_ENABLE_V1_MULTIPROCESSING="0",
                    KLORA_DFLASH_AUDIT="1",
                    KLORA_RUNTIME_AUDIT_PATH=str(directory / "audit"),
                    KLORA_PARITY_ARM_FILE=str(directory / "arm.flag"),
                    KLORA_PARITY_SEQUENCE_MAX="4096",
                    KLORA_AUDIT_FLUSH_EVERY="0",
                )
                if kind == "native":
                    env.update(
                        PYTHONPATH=str(ROOT / "klora/runtime/true_width_overlay"),
                        KLORA_TRUE_WIDTH="0",
                    )
                    for key in list(env):
                        if key.startswith("KLORA_DYNAMIC_WEIGHT_BANKS") or key.startswith("KLORA_BANK_"):
                            env.pop(key)
                else:
                    env.update(
                        PYTHONPATH=str(ROOT / "klora/runtime/dynamic_weight_bank_overlay"),
                        KLORA_TRUE_WIDTH="1", KLORA_TRUE_WIDTH_BUDGETS="3,7,8",
                        KLORA_DYNAMIC_WEIGHT_BANKS=json.dumps(
                            {str(key): str(value) for key, value in SPECIALISTS.items()},
                            separators=(",", ":"),
                        ),
                        KLORA_BANK_COMPILE_CACHE_ROOT=str(directory / "compile-cache"),
                    )
                with (run / f"{name}.console.log").open("w") as log:
                    subprocess.run(
                        [
                            "/home/genai/.pixi/envs/default/bin/python", "-u",
                            str(ROOT / "klora/scripts/dynamic_bank_parity_worker.py"),
                            "--kind", kind, "--k", str(k), "--label", args.label,
                            "--gpu", str(args.gpu), "--port", str(args.port),
                        ],
                        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                        check=True, timeout=1200,
                    )
            native_record, native = parity_record(run / f"native-k{k}", k)
            bank_record, bank = parity_record(run / f"bank-k{k}", k)
            assert native["active"] == bank["active"] == 4
            assert native["graph"] == bank["graph"] == "FULL"
            assert native["query_width"] == bank["query_width"] == k + 1
            assert native["draft_logits_enabled"] and bank["draft_logits_enabled"]
            assert bank["weight_bank"] == k
            assert np.any(np.asarray(native["candidate_ids"]) != 0)
            assert np.any(np.asarray(bank["candidate_ids"]) != 0)
            native_canonical = canonical(native)
            bank_canonical = canonical(bank)
            assert native_canonical.keys() == bank_canonical.keys()
            candidate_equal = all(
                native_canonical[position]["candidate_ids"]
                == bank_canonical[position]["candidate_ids"]
                for position in native_canonical
            )
            scores_equal = all(
                native_canonical[position]["candidate_scores"]
                == bank_canonical[position]["candidate_scores"]
                for position in native_canonical
            )
            drafts_equal = all(
                native_canonical[position]["tokens"]
                == bank_canonical[position]["tokens"]
                for position in native_canonical
            )
            if not scores_equal:
                differences = []
                for position in native_canonical:
                    left = np.asarray(native_canonical[position]["candidate_scores"], dtype=float)
                    right = np.asarray(bank_canonical[position]["candidate_scores"], dtype=float)
                    differences.append(float(np.max(np.abs(left - right))))
                checks[f"k{k}_maximum_score_difference"] = max(differences)
            native_output = uf.read_json(run / f"native-k{k}/result.json")["output_tokens"]
            bank_output = uf.read_json(run / f"bank-k{k}/result.json")["output_tokens"]
            config = bank_record["weight_bank_config"]
            assert config["frozen_context_tensors_equal"]
            assert config["live_kv_projection_checks"] == 15
            assert config["attention_and_kv_cache_shared"]
            states = bank_record["weight_bank_capture_state"]
            assert set(states) == {"3", "7", "8"}
            executions = {state["execution"] for state in states.values()}
            assert executions <= {"eager", "compiled"} and len(executions) == 1
            if executions == {"compiled"}:
                assert all(state["first_compile"] is False for state in states.values())
            else:
                assert all(state["first_compile"] is None for state in states.values())
            cache_dirs = [state["compile_cache_dir"] for state in states.values()]
            assert len(set(cache_dirs)) == 3
            capture_kv = [capture["kv_cache_ptrs"] for capture in bank_record["captures"].values()]
            assert all(pointers == capture_kv[0] and pointers for pointers in capture_kv)
            assert set(bank_record["captures"]) == {"3", "7", "8"}
            owned_ptrs = {}
            for capture_k, capture in bank_record["captures"].items():
                assert capture["weight_bank"] == int(capture_k)
                assert capture["query_width"] == int(capture_k) + 1
                for name, tensor in capture["weight_ptrs"].items():
                    if name == "context_kv_weight" or name == "fused_kv_weight":
                        continue
                    pointer = tensor["ptr"]
                    assert pointer not in owned_ptrs, (
                        "Unexpected shared Draft/selector storage",
                        pointer, owned_ptrs.get(pointer), (capture_k, name),
                    )
                    owned_ptrs[pointer] = (capture_k, name)
            assert candidate_equal and scores_equal and drafts_equal, (
                k, candidate_equal, scores_equal, drafts_equal,
                checks.get(f"k{k}_maximum_score_difference"),
            )
            assert native_output == bank_output
            checks[f"k{k}"] = {
                "candidate_ids_equal": candidate_equal,
                "candidate_scores_equal": scores_equal,
                "sampled_drafts_equal": drafts_equal,
                "final_output_tokens_equal": True,
                "graph": "FULL", "query_width": k + 1,
                "weight_bank": k, "execution": next(iter(executions)),
                "isolated_compile_caches": cache_dirs,
                "frozen_context_and_live_kv_equal": True,
                "shared_kv_across_captures": True,
            }
            save(run / "partial.json", checks)

        name = "switch"
        directory = run / name
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE="1",
            VLLM_ENABLE_V1_MULTIPROCESSING="0",
            PYTHONPATH=str(ROOT / "klora/runtime/dynamic_weight_bank_overlay"),
            KLORA_DFLASH_AUDIT="1", KLORA_TRUE_WIDTH="1",
            KLORA_TRUE_WIDTH_BUDGETS="3,7,8",
            KLORA_DYNAMIC_WEIGHT_BANKS=json.dumps(
                {str(key): str(value) for key, value in SPECIALISTS.items()},
                separators=(",", ":"),
            ),
            KLORA_BANK_COMPILE_CACHE_ROOT=str(directory / "compile-cache"),
            KLORA_RUNTIME_AUDIT_PATH=str(directory / "audit"),
            KLORA_PARITY_ARM_FILE=str(directory / "arm.flag"),
            KLORA_PARITY_SEQUENCE_MAX="4096", KLORA_AUDIT_FLUSH_EVERY="0",
        )
        with (run / "switch.console.log").open("w") as log:
            subprocess.run(
                [
                    "/home/genai/.pixi/envs/default/bin/python", "-u",
                    str(ROOT / "klora/scripts/dynamic_bank_parity_worker.py"),
                    "--kind", "switch", "--label", args.label,
                    "--gpu", str(args.gpu), "--port", str(args.port),
                ],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                check=True, timeout=1200,
            )
        switch_record = next(
            record for record in audit_records(directory) if record.get("switch_sequence")
        )
        sequence = switch_record["switch_sequence"]
        compressed = []
        for event in sequence:
            value = event["requested"]
            if not compressed or compressed[-1] != value:
                compressed.append(value)
        index = 0
        for value in compressed:
            if index < 4 and value == (8, 7, 3, 8)[index]:
                index += 1
        assert index == 4, compressed
        kv_sequences = [event["kv_cache_ptrs"] for event in sequence]
        assert all(pointers == kv_sequences[0] and pointers for pointers in kv_sequences)
        for event in sequence:
            assert event["weight_bank"] == event["requested"]
        checks["switch_8_7_3_8"] = {
            "observed": True, "compressed_requested_k": compressed,
            "events": len(sequence), "same_kv_storage_throughout": True,
            "weight_bank_matches_requested_k": True,
        }
        save(run / "result.json", {
            "label": args.label, "checks": checks,
            "comparison": "exact per-request candidate IDs, realized scores and sampled drafts",
            "finished_at": time.time(),
        })
        save(run / "status.json", {"state": "completed", "exit_code": 0, "pid": os.getpid()})
        (run / "exit_code").write_text("0\n")
    except BaseException as error:
        save(run / "failure.json", {"error": repr(error), "traceback": traceback.format_exc()})
        save(run / "status.json", {"state": "failed", "exit_code": 1, "error": repr(error)})
        (run / "exit_code").write_text("1\n")
        raise


if __name__ == "__main__":
    main()
