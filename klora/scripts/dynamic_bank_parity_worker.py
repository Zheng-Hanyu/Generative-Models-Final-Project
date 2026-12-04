#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import unified_framework as uf

SPECIALISTS = {
    3: ROOT / "checkpoints/klora/dynamic_k3_specialist_e2_20261204_01/merged",
    7: ROOT / "checkpoints/klora/dynamic_k7_specialist_e2_20261204_01/merged",
    8: ROOT / "checkpoints/klora/dynamic_k8_specialist_e2_20261204_01/merged",
}
PROMPTS = [
    "Explain how a water pump works.",
    "Write a short paragraph about rain.",
    "Describe a pendulum experiment.",
    "Give a Python function to sum a list.",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["native", "bank", "switch"], required=True)
    parser.add_argument("--k", type=int, choices=[3, 7, 8])
    parser.add_argument("--label", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--port", type=int, default=24993)
    args = parser.parse_args()
    if args.kind != "switch":
        assert args.k is not None
    name = args.kind if args.kind == "switch" else f"{args.kind}-k{args.k}"
    run = ROOT / "report/klora/runs" / args.label / name
    run.mkdir(parents=True, exist_ok=True)
    assert not (run / "status.json").exists(), f"Refusing to reuse {run}"
    arm = run / "arm.flag"
    try:
        uf.write_json(run / "status.json", {
            "state": "running", "pid": os.getpid(), "kind": args.kind, "k": args.k,
        })
        with uf.reserve_gpu(argparse.Namespace(gpu=args.gpu, port=args.port)):
            from vllm import LLM, SamplingParams
            spec = {
                "method": "dflash", "quantization": "mxfp8",
                "draft_sample_method": "probabilistic",
            }
            if args.kind == "native":
                spec.update(model=str(SPECIALISTS[args.k]), num_speculative_tokens=args.k)
            else:
                spec.update(model=str(SPECIALISTS[8]), num_speculative_tokens=8)
                if args.kind == "bank":
                    spec["num_speculative_tokens_per_batch_size"] = [[1, 32, args.k]]
                else:
                    spec["num_speculative_tokens_per_batch_size"] = [
                        [1, 1, 8], [2, 4, 7], [5, 8, 8], [9, 16, 7], [17, 32, 3],
                    ]
            llm = LLM(
                model="/home/model/Qwen3.8-27B-FP8", language_model_only=True,
                enable_prefix_caching=False, generation_config="vllm",
                max_model_len=4096, max_num_seqs=32, max_num_batched_tokens=4096,
                gpu_memory_utilization=0.55, attention_backend="TRITON_ATTN",
                compilation_config={
                    "decode_cudagraph_capture_request_sizes": uf.CAPTURE_SIZES,
                },
                speculative_config=spec,
            )
            llm.generate(
                ["Warm the native service without parity collection."],
                SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
                use_tqdm=False,
            )
            arm.write_text("armed\n")
            result = {"kind": args.kind, "k": args.k}
            if args.kind == "switch":
                outputs = []
                for stage, count in enumerate((1, 4, 32, 1)):
                    prompts = [
                        f"Stage {stage}, instrument {i}: describe a useful laboratory tool."
                        for i in range(count)
                    ]
                    generated = llm.generate(
                        prompts,
                        SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
                        use_tqdm=False,
                    )
                    tokens = [list(item.outputs[0].token_ids) for item in generated]
                    assert all(len(row) == 8 for row in tokens)
                    outputs.append({"active": count, "tokens": tokens})
                result["stages"] = outputs
            else:
                generated = llm.generate(
                    PROMPTS,
                    SamplingParams(temperature=0, max_tokens=32, ignore_eos=True),
                    use_tqdm=False,
                )
                result["output_tokens"] = [
                    list(item.outputs[0].token_ids) for item in generated
                ]
            arm.unlink()
            uf.write_json(run / "result.json", result)
            if hasattr(llm.llm_engine, "shutdown"):
                llm.llm_engine.shutdown()
        uf.write_json(run / "status.json", {
            "state": "completed", "exit_code": 0, "pid": os.getpid(),
            "finished_at": time.time(),
        })
    except BaseException as error:
        uf.write_json(run / "failure.json", {
            "error": repr(error), "traceback": traceback.format_exc(),
        })
        uf.write_json(run / "status.json", {
            "state": "failed", "exit_code": 1, "pid": os.getpid(), "error": repr(error),
        })
        raise


if __name__ == "__main__":
    main()
