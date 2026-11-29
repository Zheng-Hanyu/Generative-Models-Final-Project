"""Qwen FP8 tree verification experiment. Execute on genAI with the project vLLM environment."""

import argparse
import hashlib
import json
import os
import random
import shlex
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / os.getenv("TREE_RUN_DIR", "results-tree-study")
TARGET = os.getenv("TREE_TARGET", "/home/model/Qwen3.8-27B-FP8")
MODEL_DIR = Path(os.getenv("TREE_MODEL_DIR", ROOT / "models"))
DATA = Path(os.getenv("TREE_PROMPTS", ROOT / "data/spec_bench/question.jsonl"))
if not DATA.exists() and "TREE_PROMPTS" not in os.environ:
    DATA = ROOT / "group-baselines/data/spec_bench/question.jsonl"
MODELS = {"dflash2": "Qwen3.8-27B-DFlash2"}


def run_meta(phase, args):
    """Record the numeric path and commit next to every produced artifact."""
    try:
        git = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        git = None
    files = (
        "run.py",
        "hooks.py",
        "packed.py",
        "mask.py",
        "commit.py",
        "gdn_wy.py",
        "trees.py",
    )
    source = {
        name: hashlib.sha256((ROOT / "tree_study" / name).read_bytes()).hexdigest()
        for name in files
    }
    return {
        "phase": phase,
        "features": {
            key: phase == "live" and getattr(args, key)
            for key in (
                "fused_kv",
                "mlp_graph",
                "gdn_graph",
                "adaptive_tree",
                "graph_shrink",
                "merge_decoder_graphs",
            )
        },
        "verifier": "tree-wy" if phase == "live" else "native-ar",
        "effective_combined_decoder_graph": phase == "live"
        and args.mlp_graph
        and args.gdn_graph,
        "effective_layer_graph_merge": (
            phase == "live"
            and args.mlp_graph
            and args.gdn_graph
            and args.merge_decoder_graphs
        ),
        "split_bf16": phase == "live",
        "budget": args.budget,
        "branching": args.branching,
        "target": TARGET,
        "vllm": version("vllm"),
        "source_sha256": source,
        "data": str(DATA),
        "sample_count": os.getenv("TREE_SAMPLES"),
        "gpu": args.gpu,
        "gpu_memory_utilization": gpu_memory_utilization(args),
        "model": args.model,
        "slots": args.slots,
        "tokens": args.tokens,
        "concurrency": args.concurrency,
        "continuous": args.continuous,
        "ragged": args.ragged,
        "gdn_kernel": os.environ.get("VLLM_GDN_DECODE_KERNEL"),
        "packed_single_token": os.environ.get(
            "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE"
        ),
        "git": git,
        "argv": sys.argv,
    }


def gpu_memory_utilization(args):
    default = "0.38"
    return float(os.getenv("TREE_GPU_MEM", default))


def prompts():
    rows = [json.loads(s) for s in DATA.read_text().splitlines()]
    if os.getenv("TREE_SAMPLES"):
        # Shuffle within categories, then interleave for balanced coverage.
        from collections import defaultdict
        from itertools import zip_longest

        buckets = defaultdict(list)
        for row in rows:
            buckets[row["category"]].append(row)
        rng = random.Random(20261128)
        for bucket in buckets.values():
            rng.shuffle(bucket)
        return [row for group in zip_longest(*buckets.values()) for row in group if row]
    # Use one short first-turn prompt from each of four different categories.
    result = {}
    for row in rows:
        text = row["turns"][0]
        if len(text) <= 550:
            result.setdefault(row["category"], row)
    return list(result.values())[:4]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["ar", "live"])
    p.add_argument("--model", choices=list(MODELS), default="dflash2")
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--slots", type=int, choices=(8, 16), default=16)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--without-fused-kv",
        dest="fused_kv",
        action="store_false",
        help="Use the existing unfused KV gather.",
    )
    p.add_argument(
        "--without-mlp-graph",
        dest="mlp_graph",
        action="store_false",
        help="Disable MLP graph replay and the combined decoder graph.",
    )
    p.add_argument(
        "--without-gdn-graph",
        dest="gdn_graph",
        action="store_false",
        help="Disable GDN graph replay and the combined decoder graph.",
    )
    p.add_argument(
        "--without-adaptive-tree",
        dest="adaptive_tree",
        action="store_false",
        help="Use the fixed tree budget. At C>=16 use --budget 16 or 8.",
    )
    p.add_argument(
        "--without-graph-shrink",
        dest="graph_shrink",
        action="store_false",
        help="Use the original per-request layout and decoder graph batch sizes.",
    )
    p.add_argument(
        "--without-merge-decoder-graphs",
        dest="merge_decoder_graphs",
        action="store_false",
        help="Capture eligible GDN decoder layers separately.",
    )
    p.add_argument("--budget", type=int, choices=(8, 16, 32), default=32)
    p.add_argument(
        "--branching",
        type=int,
        choices=(2, 4, 8),
        default=8,
        help="Run the best-first tree only.",
    )
    p.add_argument(
        "--concurrency",
        type=int,
        nargs="+",
        default=[1],
        metavar="N",
        help="Number of simultaneous requests. Multiple values sweep cohorts in one engine.",
    )
    p.add_argument(
        "--continuous",
        action="store_true",
        help="Submit the entire prompt set and let the scheduler refill the active batch.",
    )
    p.add_argument(
        "--ragged",
        action="store_true",
        help="Use varying output limits to exercise shortened verification and batch shrinkage.",
    )
    args = p.parse_args()
    if any(c < 1 for c in args.concurrency) or len(set(args.concurrency)) != len(
        args.concurrency
    ):
        p.error("--concurrency requires distinct positive values")
    if args.phase == "live" and args.budget not in (8, 16, 32):
        p.error("Live verification requires --budget 8, 16, or 32.")
    if (
        args.phase == "live"
        and max(args.concurrency) >= 16
        and not args.adaptive_tree
        and args.budget > 16
    ):
        p.error("Fixed verification at C>=16 requires --budget 8 or 16.")
    concurrent = args.concurrency != [1] or args.continuous or args.ragged
    if args.continuous and len(args.concurrency) != 1:
        p.error("Continuous batching requires a single engine concurrency limit")
    os.environ.setdefault("VLLM_GDN_DECODE_KERNEL", "triton")
    os.environ.setdefault("VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE", "0")
    snap = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    print(shlex.join(sys.argv), snap, sep="\n", flush=True)
    selected = next(
        r.split(",") for r in snap.splitlines() if int(r.split(",")[0]) == args.gpu
    )
    if int(selected[-2]) > 4 or int(selected[-1]) != 0:
        raise RuntimeError(f"GPU {args.gpu} is occupied")
    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import torch

    from vllm import LLM, SamplingParams

    OUT.mkdir(parents=True, exist_ok=True)
    meta_name = (
        f"meta-{args.phase}"
        + (f"-{args.model}" if args.model else "")
        + ("" if args.phase == "ar" else f"-{args.slots}")
        + ".json"
    )
    if args.phase == "live":
        flags = [
            name
            for name in (
                "fused_kv",
                "mlp_graph",
                "gdn_graph",
                "smoke",
            )
            if getattr(args, name)
        ]
        if flags:
            meta_name = meta_name[:-5] + "-" + "-".join(flags) + ".json"
    if args.budget:
        meta_name = meta_name[:-5] + f"-n{args.budget}.json"
    if concurrent:
        meta_name = meta_name[:-5] + "-c" + "_".join(map(str, args.concurrency))
        meta_name += (
            ("-continuous" if args.continuous else "")
            + ("-ragged" if args.ragged else "")
            + ".json"
        )
    (OUT / meta_name).write_text(json.dumps(run_meta(args.phase, args), indent=2))
    spec = None
    if args.phase != "ar":
        from hooks import Study

        capacity = max(args.slots, args.budget - 1)
        study = Study(args.slots, capacity, max(args.concurrency))
        study.adaptive_tree = args.adaptive_tree
        study.verifier.graph_shrink = args.graph_shrink
        study.verifier.merge_decoder_graphs = args.merge_decoder_graphs
        study.verifier.fused_kv = args.fused_kv
        study.verifier.mlp_graph = args.mlp_graph
        study.verifier.gdn_graph = args.gdn_graph
        assert args.model
        spec = {
            "method": "dflash",
            "model": str(MODEL_DIR / MODELS[args.model]),
            "num_speculative_tokens": capacity,
            "rejection_sample_method": "standard",
        }
        study.install()
    llm = LLM(
        model=TARGET,
        tensor_parallel_size=1,
        enforce_eager=True,
        attention_backend="FLASH_ATTN",
        max_model_len=2048,
        max_num_seqs=max(args.concurrency),
        max_num_batched_tokens=2048,
        enable_prefix_caching=False,
        gpu_memory_utilization=gpu_memory_utilization(args),
        async_scheduling=False,
        seed=0,
        speculative_config=spec,
        disable_log_stats=True,
        enable_flashinfer_autotune=False,
    )
    tokenizer = llm.get_tokenizer()
    rows = prompts()
    cases = []
    categories = {}
    for row in rows:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["turns"][0]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        if len(ids) + args.tokens + 32 > 2048:
            continue
        cases.append((str(row["question_id"]), list(ids)))
        categories[str(row["question_id"])] = row["category"]
        if os.getenv("TREE_SAMPLES") and len(cases) == int(os.environ["TREE_SAMPLES"]):
            break
    if os.getenv("TREE_SAMPLES") and len(cases) != int(os.environ["TREE_SAMPLES"]):
        raise ValueError("Insufficient eligible prompts for the requested sample size")

    def generate_batch(prompts, lengths):
        res = llm.generate(
            [{"prompt_token_ids": ids} for ids in prompts],
            [
                SamplingParams(
                    temperature=0, max_tokens=length, ignore_eos=True, detokenize=False
                )
                for length in lengths
            ],
            use_tqdm=False,
        )
        return [list(row.outputs[0].token_ids) for row in res]

    def generate(ids, length):
        return generate_batch([ids], [length])[0]

    generate(cases[0][1], 8)

    def requested_lengths(offset, size):
        if not args.ragged:
            return [args.tokens] * size
        return [
            max(1, args.tokens - ((offset + i) * 7 % max(1, args.tokens // 2)))
            for i in range(size)
        ]

    if args.phase == "ar" and concurrent:
        for concurrency in args.concurrency:
            size = len(cases) if args.continuous else concurrency
            result = {}
            for offset in range(0, len(cases), size):
                group = cases[offset : offset + size]
                start = time.perf_counter()
                outputs = generate_batch(
                    [ids for _, ids in group], requested_lengths(offset, len(group))
                )
                seconds = time.perf_counter() - start
                for (key, ids), tokens in zip(group, outputs, strict=True):
                    result[key] = {
                        "prompt": ids,
                        "tokens": tokens,
                        "category": categories[key],
                    }
                print(
                    f"AR C={concurrency} offset={offset} "
                    f"{sum(map(len, outputs)) / seconds:.1f} tok/s",
                    flush=True,
                )
            suffix = ("-continuous" if args.continuous else "") + (
                "-ragged" if args.ragged else ""
            )
            (OUT / f"ar-c{concurrency}{suffix}.json").write_text(json.dumps(result))
        return
    if args.phase == "ar":
        result = {}
        for key, ids in cases:
            start = time.perf_counter()
            tokens = generate(ids, args.tokens)
            result[key] = {
                "prompt": ids,
                "tokens": tokens,
                "seconds": time.perf_counter() - start,
                "category": categories[key],
            }
            print("AR", len(result), "/", len(cases), key, flush=True)
        tmp = OUT / "ar.json.tmp"
        tmp.write_text(json.dumps(result))
        tmp.replace(OUT / "ar.json")
        return
    oracle = json.loads((OUT / "ar.json").read_text())
    if any(
        key not in oracle
        or ids != oracle[key]["prompt"]
        or len(oracle[key]["tokens"]) < args.tokens
        for key, ids in cases
    ):
        raise ValueError("Prompt selection or generation length differs from AR oracle")
    mode, n, k, depth = "best", args.budget, args.branching, args.slots
    if args.smoke:
        cases = cases[: max(args.concurrency)]

    suffix = "-c" + "_".join(map(str, args.concurrency))
    suffix += ("-continuous" if args.continuous else "") + (
        "-ragged" if args.ragged else ""
    )
    suffix += f"-n{args.budget or 'grid'}-k{args.branching or 'grid'}"
    path = OUT / f"live{suffix}-{args.model}-{args.slots}.jsonl"
    strict_match = True
    for concurrency in args.concurrency:
        study.start(mode, n, k, depth)
        warm = cases[:concurrency]
        generate_batch([ids for _, ids in warm], [min(args.tokens, n + 8)] * len(warm))
        size = len(cases) if args.continuous else concurrency
        for repeat in range(args.repeat):
            for offset in range(0, len(cases), size):
                group = cases[offset : offset + size]
                lengths = requested_lengths(offset, len(group))
                study.start(mode, n, k, depth)
                torch.cuda.synchronize()
                start = time.perf_counter()
                outputs = generate_batch([ids for _, ids in group], lengths)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                rows = [
                    {
                        "prompt": key,
                        "prompt_tokens": len(ids),
                        "tokens": tokens,
                        "expected_tokens": length,
                        "match": tokens == oracle[key]["tokens"][:length],
                    }
                    for (key, ids), tokens, length in zip(
                        group, outputs, lengths, strict=True
                    )
                ]
                record = dict(
                    model=args.model,
                    mode=mode,
                    budget=n,
                    branching=k,
                    depth=depth,
                    concurrency=concurrency,
                    continuous=args.continuous,
                    ragged=args.ragged,
                    repeat=repeat,
                    seconds=seconds,
                    requests=rows,
                    output_tps=sum(map(len, outputs)) / seconds,
                    captured_merged_decoders=sum(
                        isinstance(key[0], tuple)
                        for key in study.verifier.decoder_graphs
                    ),
                    captured_batch_decoders=sum(
                        len(key[2]) == 2 for key in study.verifier.decoder_graphs
                    ),
                    match=all(row["match"] for row in rows),
                    gpu=args.gpu,
                    command=shlex.join(sys.argv),
                    **study.metrics(),
                )
                strict_match &= record["match"]
                with path.open("a") as f:
                    print(json.dumps(record), file=f)
                print(
                    f"C={concurrency} N={n} repeat={repeat} offset={offset} "
                    f"{record['output_tps']:.1f} tok/s match={record['match']} "
                    f"tree batches={record['tree_batch_sizes']} "
                    f"native steps={record['native_speculative_steps']}",
                    flush=True,
                )
    if not strict_match:
        raise SystemExit(f"Token mismatch against the AR reference. See {path}")


if __name__ == "__main__":
    main()
