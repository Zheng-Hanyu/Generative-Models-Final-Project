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
MODELS = {
    "dflash2": "Qwen3.8-27B-DFlash2",
    "dspine": "Qwen3.8-27B-DSpine-b16",
}

TREE_POLICIES = (
    "conditional", "shrink", "spine", "history", "history-strong", "depth",
    "repair", "repair-strong", "ancestor",
    "depth-light", "depth-strong", "depth-sparse", "depth-sparse16",
    "depth-sharp", "depth-soft", "lookup-root", "lookup-branch", "replay-main", "replay-fork", "graph-depth", "graph-soft", "graph-soft-tile8", "graph-soft-tile32", "graph-soft-tile64",
    "graph-soft-padbf16", "graph-soft-padall", "graph-online8", "graph-online32", "graph-fit-row", "graph-fit-path", "graph-fit-half", "graph-fit-relative", "graph-fit-replace", "graph-sem", "graph-sem-swap",
    "graph-cover-mid", "graph-cover-deep", "graph-cover-fork",
    "graph-fast-mem1", "graph-fast-mem2", "graph-fast-mem3", "graph-fast-mem1high", "graph-fast-mem2high",
    "graph-fast-bridge1", "graph-fast-bridge2", "graph-fast-amplify", "graph-fast-pool", "graph-fast-risk", "graph-fast-flat",
    "graph-fast-cache", "graph-fast-fp8", "graph-fast-v32768", "graph-fast-v65536",
)
SCORE_POLICIES = (*TREE_POLICIES, "native", "graph-dflash2")


def source_metadata(phase, args):
    """Capture the source identity before loading the engine."""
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
        "dspine_miss.py",
        "attention_graph.py",
        "native_bench.py",
        "paged_tree_attention.py",
        "target_graph.py",
        "dflash_fp8.py",
        "certified_head.py",
        "fused_head.py",
        "feature_pack.py",
        "rblock.py",
        "act_quant.py",
        "prompt_chain.py",
        "split_wy.py",
        "commit_graph.py",
        "two_level.py",
        "load_bench.py",
        "stage_timing.py",
        "q_mlp.py",
        "ragged_gdn.py",
    )
    source = {
        name: hashlib.sha256((Path(__file__).resolve().parent / name).read_bytes()).hexdigest()
        for name in files
    }
    if phase == "live" and args.score_policy.startswith("graph-"):
        source["dspine_graph.py"] = hashlib.sha256(Path(__file__).with_name("dspine_graph.py").read_bytes()).hexdigest()
    if phase == "live" and args.model == "dspine":
        port = (
            "tree_study/prepare_dspine.py",
            "tree_study/dspine_repair.py",
            "tree_study/dspine_lookup.py",
            "tree_study/dspine_replay.py",
            "tree_study/dspine_graph.py",
            "tree_study/dspine_calibration.py",
            "tree_study/dspine_branch_fit.py",
            "tree_study/dspine_semantic_probe.py",
            "tree_study/dspine_fast_scores.py",
            "tree_study/dspine_suffix_memory.py",
            "src/vllm/model_executor/models/qwen3_dspine.py",
            "src/vllm/v1/worker/gpu/spec_decode/dspine/speculator.py",
            "src/vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py",
        )
        source.update(
            (path, hashlib.sha256((ROOT / path).read_bytes()).hexdigest())
            for path in port
        )
    return git, source


def run_meta(phase, args, git, source):
    tree = phase == "live" and args.score_policy != "native"
    return {
        "phase": phase,
        "features": {
            key: tree and getattr(args, key)
            for key in (
                "fused_kv",
                "mlp_graph",
                "gdn_graph",
                "adaptive_tree",
                "graph_shrink",
                "merge_decoder_graphs",
            )
        },
        "verifier": (
            "native-ar" if phase == "ar" else
            "native-chain" if args.score_policy == "native" else "tree-wy"
        ),
        "effective_combined_decoder_graph": tree
        and args.mlp_graph
        and args.gdn_graph,
        "effective_layer_graph_merge": (
            tree
            and args.mlp_graph
            and args.gdn_graph
            and args.merge_decoder_graphs
        ),
        "split_bf16": tree and not args.packed_gemm,
        "target_attention_graph": args.target_attention_graph,
        "paged_attention": args.paged_attention or args.full_tree_graph or args.split_wy or args.fuse_kv_write,
        "split_wy": args.split_wy,
        "wy_pdl": os.getenv("TREE_WY_PDL") == "1",
        "wy_share_gram": os.getenv("TREE_WY_SHARE_GRAM") == "1",
        "reuse_commit_gates": os.getenv("TREE_REUSE_COMMIT_GATES") == "1",
        "all_batch_graphs": os.getenv("TREE_ALL_BATCH_GRAPHS") == "1",
        "fuse_kv_write": args.fuse_kv_write,
        "direct_attention": os.getenv("TREE_DIRECT_ATTENTION") == "1",
        "fused_rank": os.getenv("TREE_FUSED_RANK") == "1",
        "two_level": os.getenv("TREE_TWO_LEVEL") == "1",
        "tlv_handoff_graph": os.getenv("TREE_TLV_HANDOFF_GRAPH") == "1",
        "q_mlp_nvfp4": os.getenv("TREE_Q_NVFP4") == "1",
        "q_shortlist": os.getenv("TREE_Q_SHORTLIST") == "1",
        "q_w4a16": os.getenv("TREE_Q_W4A16") == "1",
        "q_attention_4bit": os.getenv("TREE_Q_ATTN4") == "1",
        "limit_score_depth": os.getenv("TREE_LIMIT_SCORE_DEPTH") == "1",
        "fused_head": os.getenv("TREE_FUSED_HEAD") == "1",
        "fused_feature_pack": os.getenv("TREE_FUSED_FEATURE_PACK") == "1",
        "pack_draft_blocks": os.getenv("TREE_PACK_DRAFT_BLOCKS") == "1",
        "rblock_graph": os.getenv("TREE_RBLOCK_GRAPH") == "1",
        "batch_views": os.getenv("TREE_BATCH_VIEWS") == "1",
        "ragged_target_graph": os.getenv("TREE_RAGGED_TARGET_GRAPH") == "1",
        "native_prefill_graph": os.getenv("TREE_NATIVE_PREFILL_GRAPH") == "1",
        "act_quant": os.getenv("TREE_ACT_QUANT") == "1",
        "prompt_chain": os.getenv("TREE_PROMPT_CHAIN") == "1",
        "all_proposal_graphs": os.getenv("TREE_ALL_PROPOSAL_GRAPHS") == "1",
        "certified_head": args.certified_head,
        "ragged_budget": args.ragged_budget,
        "full_tree_graph": args.full_tree_graph,
        "draft_fp8": args.draft_fp8,
        "batch_node_budget": args.batch_node_budget,
        "packed_gemm": args.packed_gemm,
        "budget": args.budget,
        "branching": args.branching,
        "target": TARGET,
        "vllm": version("vllm"),
        "source_sha256": source,
        "data": str(ROOT / "src/SpecPilot/research/bench/splits/dev" if args.specpilot_dev else DATA),
        "specpilot_dev": args.specpilot_dev,
        "sample_count": os.getenv("TREE_SAMPLES"),
        "sample_offset": int(os.getenv("TREE_SAMPLE_OFFSET", "0")),
        "gpu": args.gpu,
        "gpu_memory_utilization": gpu_memory_utilization(args),
        "model": args.model,
        "score_policy": args.score_policy,
        "transition_top_k": args.transition_top_k,
        "draft_attention_backend": args.draft_attention_backend,
        "depth_diagnostics": os.environ.get("TREE_DEPTH_DIAGNOSTICS") == "1",
        "semantic_probe": os.getenv("TREE_SEMANTIC_PROBE"),
        "semantic_weights": os.getenv("TREE_SEMANTIC_WEIGHTS"),
        "branch_fit_path": os.getenv("TREE_BRANCH_TABLE"),
        "branch_fit_collect": os.getenv("TREE_COLLECT_BRANCH_FIT") == "1",
        "first_miss": os.environ.get("TREE_FIRST_MISS") == "1",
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


def parse_variant(text):
    try:
        budget, policy, top_k = text.split("/")
        return int(budget), policy, None if top_k == "16" else int(top_k)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected BUDGET/POLICY/TOP_K.") from exc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["ar", "live"])
    p.add_argument("--model", choices=("dflash2",), default="dflash2")
    p.add_argument(
        "--score-policy", choices=SCORE_POLICIES, default="conditional"
    )
    p.add_argument("--draft-attention-backend", choices=("FLASH_ATTN", "FLASHINFER"))
    p.add_argument("--transition-top-k", choices=(4, 8, 32, 64, 128), type=int)
    p.add_argument(
        "--variant", action="append", type=parse_variant, default=[],
        metavar="BUDGET/POLICY/TOP_K",
        help="Run an additional DSpine experiment in the same engine (e.g. 16/spine/8).",
    )
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--slots", type=int, choices=(7, 8, 11, 15, 16), default=None)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--specpilot-dev", action="store_true",
                   help="Use SpecPilot's dev first turns, thinking template, EOS and 2048-token cap.")
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--specpilot", action="store_true",
                   help="Use the measured B200 DFlash2 configuration for C1 or packed batches.")
    p.add_argument("--specpilot-optimized", action="store_true",
                   help="Use the B200 dev/load profile for C1, C16, C20 or C24; explicit model options override profile defaults.")
    p.add_argument("--tiled-argmax", action="store_true", help="Use the SpecPilot two-stage vocabulary reduction.")
    p.add_argument("--commit-graph", action="store_true", help="Replay LM head, accept and cache commit together for captured target batches.")
    p.add_argument("--pack-ragged-gdn", action="store_true", help="Batch variable-width GDN mixers across requests.")
    p.add_argument("--ragged-budget", action="store_true",
                   help="Allocate a shared node budget by best-first prefix scores.")
    p.add_argument("--certified-head", action="store_true",
                   help="Use SpecPilot's INT8 screening with BF16 target rescoring during greedy tree verification.")
    p.add_argument("--fuse-kv-write", action="store_true",
                   help="Write current K/V inside the suffix attention kernel.")
    p.add_argument("--split-wy", action="store_true", help="Factor tree-WY per head and reuse across state tiles.")
    p.add_argument("--batch-node-budget", type=int, help="Maximum packed verify rows across active requests.")
    p.add_argument("--packed-gemm", action="store_true",
                   help="Use full packed GEMMs and the vLLM packed gated norm across requests.")
    p.add_argument("--draft-fp8", choices=("head", "backbone", "all"),
                   help="Use a reduced FP8 candidate head and/or FP8 draft projections.")
    p.add_argument("--full-tree-graph", action="store_true",
                   help="Capture the full fixed-width C1 verifier with paged tree attention.")
    p.add_argument("--paged-attention", action="store_true",
                   help="Use vLLM page tables directly for single-request tree attention.")
    p.add_argument("--target-attention-graph", action="store_true",
                   help="Replay C1 QKV projection and the output projection/MLP around dynamic target attention.")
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
    p.add_argument("--budget", type=int, choices=(8, 9, 16, 32, 48, 64), default=32)
    p.add_argument("--async-tree", action="store_true", help="Overlap scheduling and fixed-width tree verification.")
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
    p.add_argument("--specpilot-load", action="store_true",
                   help="Use SpecPilot's closed-loop shuffled load protocol and record per-request latency.")
    args = p.parse_args()
    if args.specpilot_optimized:
        if args.concurrency not in ([1], [16], [20], [24]):
            p.error("--specpilot-optimized supports one measured concurrency level")
        p.set_defaults(specpilot=True)
        if args.concurrency in ([1], [24]):
            os.environ.setdefault("TREE_ACT_QUANT", "1")
        if args.concurrency != [1]:
            p.set_defaults(adaptive_tree=False, budget=9, slots=8, draft_fp8="all",
                           async_tree=True, commit_graph=True)
            os.environ.setdefault("TREE_ALL_BATCH_GRAPHS", "1")
            os.environ.setdefault("TREE_FUSED_RANK", "1")
        args = p.parse_args()
    if args.specpilot_load:
        if len(args.concurrency) != 1 or args.concurrency[0] not in (16,20,24) or args.variant:
            p.error("--specpilot-load requires one of the official load levels (16, 20, 24)")
        args.specpilot_dev = True
    if os.getenv("TREE_TWO_LEVEL") == "1" and not (args.phase == "live" and args.specpilot
            and args.concurrency == [1] and args.budget == 32):
        p.error("Two-level verification requires the C1 32-node SpecPilot tree")
    if args.specpilot:
        if args.phase != "live" or args.model != "dflash2" or args.score_policy not in ("conditional", "graph-dflash2") or args.variant:
            p.error("--specpilot is a DFlash2 tree configuration")
        args.full_tree_graph = True
        args.paged_attention = True
        if args.concurrency == [1]:
            args.score_policy = "graph-dflash2"
        else:
            args.packed_gemm = True
            args.split_wy = True
            if args.batch_node_budget is None and args.adaptive_tree:
                args.batch_node_budget = 192
    if args.specpilot_dev:
        if args.ragged or args.smoke:
            p.error("SpecPilot dev uses its original output cap and full prompt set")
        args.tokens = 2048
    max_length = 8192 if args.specpilot_dev else 2048
    if args.model == "dspine" and args.draft_attention_backend is None:
        args.draft_attention_backend = "FLASH_ATTN"
    if args.slots is None:
        args.slots = 15 if args.model == "dspine" else 16
    supported_slots = (7, 8, 11, 15) if args.model == "dspine" else (8, 16)
    if args.slots not in supported_slots:
        p.error(f"{args.model} supports draft slots {supported_slots}.")
    if args.variant and (args.phase != "live" or args.model != "dspine"):
        p.error("--variant requires live DSpine decoding.")
    variants = [(args.budget, args.score_policy, args.transition_top_k), *args.variant]
    if len(set(variants)) != len(variants):
        p.error("Please specify each variant once.")
    for budget, policy, top_k in variants:
        if policy.startswith("graph-sem") and (top_k != 64 or args.branching != 8 or not os.getenv("TREE_SEMANTIC_WEIGHTS")):
            p.error("Semantic branch correction requires frozen weights, 64 candidates and branching 8")
        if policy.startswith("graph-fit-") and (top_k != 64 or args.branching != 8 or not os.getenv("TREE_BRANCH_TABLE")):
            p.error("Calibrated scoring requires branching 8, 64 candidates, and TREE_BRANCH_TABLE")
        if policy.startswith("graph-") and ((args.concurrency != [1] and policy != "graph-dflash2") or args.draft_attention_backend == "FLASHINFER"):
            p.error("DSpine draft graphs require C1 FlashAttention.")
        if policy.startswith("replay-") and (args.concurrency != [1] or budget not in (8, 16, 32, 64)):
            p.error("Final-layer replay requires C1 and a power-of-two node budget.")
        if budget > 32 and args.concurrency != [1]:
            p.error("Budgets above 32 require single-request verification.")
        if budget not in (8, 9, 16, 32, 48, 64) or policy not in SCORE_POLICIES:
            p.error("Invalid budget or DSpine policy.")
        if policy == "graph-dflash2" and args.model != "dflash2":
            p.error("graph-dflash2 requires the DFlash2 model.")
        if policy not in ("conditional", "graph-dflash2", "native") and args.model != "dspine":
            p.error("The alternative score policies are only enabled for DSpine.")
        if top_k is not None and (
            top_k not in (4, 8, 32, 64, 128)
            or args.model != "dspine"
            or policy not in TREE_POLICIES or policy == "shrink"
            or args.branching > top_k
        ):
            p.error(
                "Candidate truncation requires DSpine tree decoding and branching <= top-k."
            )
    if any(c < 1 for c in args.concurrency) or len(set(args.concurrency)) != len(
        args.concurrency
    ):
        p.error("--concurrency requires distinct positive values")
    if (
        args.phase == "live"
        and max(args.concurrency) >= 16
        and not args.adaptive_tree
        and any(budget > 16 for budget, _, _ in variants)
    ):
        p.error("Fixed verification at C>=16 requires --budget 8 or 16.")
    concurrent = args.concurrency != [1] or args.continuous or args.ragged
    if args.continuous and len(args.concurrency) != 1:
        p.error("Continuous batching requires a single engine concurrency limit")
    native = args.phase == "ar" or args.score_policy == "native"
    if os.getenv("TREE_PROMPT_CHAIN") == "1" and (native or args.async_tree or args.ragged_budget or args.budget > args.slots+1
            or args.certified_head or os.getenv("TREE_FUSED_HEAD") == "1"
            or os.getenv("TREE_TWO_LEVEL") == "1" or min(args.concurrency) < 3):
        p.error("Prompt chain admission requires a synchronous multi-request greedy tree and ordinary target head")
    if args.async_tree and (native or args.variant or args.adaptive_tree or not args.paged_attention
                            or args.budget-1 < args.slots):
        p.error("--async-tree needs fixed-width paged tree proposals covering all scheduler draft slots")
    if args.commit_graph and not args.full_tree_graph:
        p.error("--commit-graph requires the full tree graph")
    if args.ragged_budget and (native or not args.batch_node_budget or args.score_policy != "conditional"):
        p.error("--ragged-budget requires conditional tree scores and --batch-node-budget")
    if args.batch_node_budget and (args.batch_node_budget < 2 * max(args.concurrency) or not args.adaptive_tree):
        p.error("The shared budget requires adaptive trees and at least two rows per request")
    if args.draft_fp8 and (native or args.model != "dflash2"):
        p.error("--draft-fp8 requires a DFlash2 tree")
    if args.variant and (native or any(policy == "native" for _, policy, _ in args.variant)):
        p.error("Native and tree runs need separate engines")
    if not native:
        os.environ.setdefault("VLLM_GDN_DECODE_KERNEL", "triton")
        os.environ.setdefault("VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE", "0")
    def device_snapshot():
        snap = subprocess.check_output(
            ["nvidia-smi", "-i", str(args.gpu),
             "--query-gpu=index,name,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True,
        ).strip()
        pids = subprocess.check_output(
            ["nvidia-smi", "-i", str(args.gpu), "--query-compute-apps=pid",
             "--format=csv,noheader,nounits"], text=True,
        ).strip()
        parts = snap.split(",")
        return snap, not pids and int(parts[-2]) <= 4 and int(parts[-1]) == 0

    snap, idle = device_snapshot()
    print(shlex.join(sys.argv), snap, sep="\n", flush=True)
    if not idle and os.environ.get("TREE_GPU") == str(args.gpu):
        print(f"GPU {args.gpu} is occupied; waiting before CUDA initialization", flush=True)
        while not idle:
            time.sleep(10)
            snap, idle = device_snapshot()
        print(f"GPU is idle: {snap}", flush=True)
    elif not idle:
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
    git, source = source_metadata(args.phase, args)

    def write_meta(args):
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
        if args.score_policy != "conditional":
            meta_name = meta_name[:-5] + f"-{args.score_policy}.json"
        if args.transition_top_k is not None:
            meta_name = meta_name[:-5] + f"-top{args.transition_top_k}.json"
        if args.target_attention_graph:
            meta_name = meta_name[:-5] + "-attention-graph.json"
        (OUT / meta_name).write_text(json.dumps(run_meta(args.phase, args, git, source), indent=2))

    spec = None
    if native:
        from native_bench import count_replays
        replay_counts = count_replays()
        if args.phase == "live":
            spec = dict(method="dflash", model=str(MODEL_DIR / MODELS[args.model]),
                        num_speculative_tokens=args.slots,
                        rejection_sample_method="standard", attention_backend=args.draft_attention_backend)
    else:
        from hooks import Study

        tree_capacities = [budget - 1 for budget, policy, _ in variants if policy != "native"]
        capacity = max([args.slots, *tree_capacities])
        study = Study(
            args.slots,
            capacity,
            max(args.concurrency),
            args.score_policy,
            transition_top_k=args.transition_top_k,
        )
        study.adaptive_tree = args.adaptive_tree
        study.batch_node_budget = args.batch_node_budget
        study.ragged_budget = args.ragged_budget
        study.verifier.split_bf16 = not args.packed_gemm
        study.draft_fp8 = args.draft_fp8
        study.verifier.attention_graph = args.target_attention_graph
        study.verifier.paged_attention = args.paged_attention or args.full_tree_graph or args.split_wy or args.fuse_kv_write
        study.verifier.fuse_kv_write = args.fuse_kv_write
        study.verifier.split_wy = args.split_wy
        study.verifier.pack_ragged_gdn = args.pack_ragged_gdn
        study.verifier.certified_head_rows = args.budget * max(args.concurrency) if args.certified_head else 0
        if args.tiled_argmax:
            from certified_head import batch_argmax
            study.verifier.argmax = batch_argmax()
        if args.commit_graph:
            from commit_graph import CommitGraphs
            study.verifier.commit_graphs = CommitGraphs(study.verifier.argmax)
        if args.full_tree_graph:
            from target_graph import TargetGraphs
            study.verifier.target_graphs = TargetGraphs()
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
            "attention_backend": args.draft_attention_backend,
        }
        study.install()
    timing = None
    if os.getenv("TREE_PAIRED_TIMING") == "1":
        from stage_timing import StageTiming
        timing = StageTiming()
        timing.install()
    prefill_graph = not native and os.getenv("TREE_NATIVE_PREFILL_GRAPH") == "1"
    engine_options = {}
    if prefill_graph:
        os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
        engine_options["compilation_config"] = dict(mode=0, cudagraph_mode="PIECEWISE",
            cudagraph_capture_sizes=[1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048])
    llm = LLM(
        model=TARGET,
        tensor_parallel_size=1,
        enforce_eager=not native and not prefill_graph,
        attention_backend="FLASH_ATTN",
        max_model_len=max_length,
        max_num_seqs=max(args.concurrency),
        max_num_batched_tokens=2048,
        enable_prefix_caching=False,
        gpu_memory_utilization=gpu_memory_utilization(args),
        async_scheduling=None if native else args.async_tree,
        seed=0,
        speculative_config=spec,
        disable_log_stats=True,
        **engine_options,
    )
    tokenizer = llm.get_tokenizer()
    if args.specpilot_dev:
        split = ROOT / "src/SpecPilot/research/bench/splits/dev"
        rows = []
        for path in sorted(split.glob("*.jsonl")):
            items = [json.loads(line) for line in path.read_text().splitlines()]
            for row in (items[:6] if args.concurrency == [1] else items):
                rows.append(dict(row, question_id=row["id"]))
        if not rows:
            raise FileNotFoundError(split)
    else:
        rows = prompts()
    cases = []
    categories = {}
    skip = int(os.getenv("TREE_SAMPLE_OFFSET", "0"))
    if skip < 0:
        raise ValueError("TREE_SAMPLE_OFFSET must be non-negative")
    for row in rows:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["turns"][0]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=args.specpilot_dev,
        )
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        if len(ids) + args.tokens + 32 > max_length:
            if args.specpilot_dev:
                raise ValueError(f"Prompt exceeds context: {row['id']}")
            continue
        if skip:
            skip -= 1
            continue
        cases.append((str(row["question_id"]), list(ids)))
        categories[str(row["question_id"])] = row["category"]
        if not args.specpilot_dev and os.getenv("TREE_SAMPLES") and len(cases) == int(os.environ["TREE_SAMPLES"]):
            break
    if not args.specpilot_dev and os.getenv("TREE_SAMPLES") and len(cases) != int(os.environ["TREE_SAMPLES"]):
        raise ValueError("Insufficient eligible prompts for the requested sample size")

    def generate_batch(prompts, lengths):
        res = llm.generate(
            [{"prompt_token_ids": ids} for ids in prompts],
            [
                SamplingParams(
                    temperature=0, max_tokens=length, ignore_eos=not args.specpilot_dev, detokenize=False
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

    if args.specpilot_load:
        from load_bench import measure
        write_meta(args)
        measure(args, llm, cases, categories, None if native else study,
                replay_counts if native else None, ROOT, OUT, timing)
        return
    if native:
        from native_bench import measure
        write_meta(args)
        measure(args, OUT, llm, cases, categories, requested_lengths, generate_batch, replay_counts, timing)
        return
    oracle_path = OUT / "ar.json"
    oracle = json.loads(oracle_path.read_text()) if oracle_path.exists() else {}
    if oracle and any(
        key not in oracle
        or ids != oracle[key]["prompt"]
        for key, ids in cases
    ):
        raise ValueError("Prompt selection or generation length differs from AR oracle")

    if args.smoke:
        cases = cases[: max(args.concurrency)]

    def benchmark_variant(args):
        write_meta(args)
        study.verifier.pad48 = {"graph-soft-padbf16": "bf16", "graph-soft-padall": "all"}.get(args.score_policy)
        study.verifier.leaf_cols = (int(args.score_policy.split("tile")[-1])
                                    if args.score_policy.startswith("graph-soft-tile") else 16)
        study.score_policy = args.score_policy
        study.transition_top_k = args.transition_top_k
        mode = "native" if args.score_policy == "native" else "best"
        n, k, depth = args.budget, args.branching, args.slots

        suffix = "-c" + "_".join(map(str, args.concurrency))
        suffix += ("-continuous" if args.continuous else "") + (
            "-ragged" if args.ragged else ""
        )
        suffix += f"-n{args.budget or 'grid'}-k{args.branching or 'grid'}"
        if args.score_policy != "conditional":
            suffix += f"-{args.score_policy}"
        if args.transition_top_k is not None:
            suffix += f"-top{args.transition_top_k}"
        if args.target_attention_graph:
            suffix += "-attention-graph"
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
                    if timing:
                        timing.start()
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
                            "match": tokens == oracle[key]["tokens"][:length] if key in oracle else None,
                        }
                        for (key, ids), tokens, length in zip(
                            group, outputs, lengths, strict=True
                        )
                    ]
                    record = dict(
                        model=args.model,
                        mode=mode,
                        score_policy=args.score_policy,
                        transition_top_k=args.transition_top_k,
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
                        captured_attention_layers=(
                            len(study.verifier.attention_graphs.entries)
                            if study.verifier.attention_graphs is not None else 0
                        ),
                        captured_draft_graphs=(
                            len(study.draft_graph.entries) if study.draft_graph is not None else 0
                        ),
                        two_level_steps=(study.verifier.two_level.steps if getattr(study.verifier, "two_level", None) else 0),
                        target_graph_replays=(study.verifier.target_graphs.replays
                                              if study.verifier.target_graphs else 0),
                        paged_batch_layer_calls=study.verifier.paged_batch_calls,
                        commit_graph_replays=study.verifier.commit_graphs.replays if study.verifier.commit_graphs else 0,
                        captured_merged_decoders=sum(
                            isinstance(key[0], tuple)
                            for key in study.verifier.decoder_graphs
                        ),
                        captured_batch_decoders=sum(
                            len(key[2]) == 2 for key in study.verifier.decoder_graphs
                        ),
                        match=all(row["match"] for row in rows) if oracle else None,
                        gpu=args.gpu,
                        command=shlex.join(sys.argv),
                        **study.metrics(),
                        **(timing.finish() if timing else {}),
                    )
                    strict_match = strict_match and record["match"] is not False
                    with path.open("a") as f:
                        print(json.dumps(record), file=f)
                    print(
                        f"C={concurrency} N={n} repeat={repeat} offset={offset} "
                        f"{record['output_tps']:.1f} tok/s match={record['match']} "
                        f"tree batches={record['tree_batch_sizes']} "
                        f"native steps={record['native_speculative_steps']}",
                        flush=True,
                    )
        return None if strict_match else path

    failed = []
    for budget, policy, top_k in variants:
        variant = argparse.Namespace(**vars(args))
        variant.budget = budget
        variant.score_policy = policy
        variant.transition_top_k = top_k
        if path := benchmark_variant(variant):
            failed.append(str(path))
    if failed and oracle:
        print("AR diagnostic differences in " + ", ".join(failed))


if __name__ == "__main__":
    main()
