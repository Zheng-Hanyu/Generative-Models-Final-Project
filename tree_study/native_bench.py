"""Time unmodified vLLM generation and count successful graph replays by owner."""
import json
import shlex
import sys
import time
from collections import Counter

import torch
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager


def count_replays():
    counts = Counter()
    replay = CudaGraphManager.run_fullgraph

    def counted(manager, desc):
        result = replay(manager, desc)
        counts[type(manager).__name__] += 1
        return result

    CudaGraphManager.run_fullgraph = counted
    return counts


def measure(args, out, llm, cases, categories, requested_lengths, generate, counts, timing=None):
    config = llm.llm_engine.vllm_config
    engine = dict(graph_mode=str(config.compilation_config.cudagraph_mode),
                  compilation=str(config.compilation_config.mode),
                  async_scheduling=config.scheduler_config.async_scheduling,
                  enforce_eager=config.model_config.enforce_eager)
    method = "ar" if args.phase == "ar" else f"chain-{args.model}-{args.slots}"
    for concurrency in args.concurrency:
        warm = cases[:concurrency]
        generate([ids for _, ids in warm], [min(args.tokens, args.budget + 8)] * len(warm))
        size = len(cases) if args.continuous else concurrency
        suffix = ("-continuous" if args.continuous else "") + ("-ragged" if args.ragged else "")
        path = out / f"native-{method}-c{concurrency}{suffix}.jsonl"
        for repeat in range(args.repeat):
            reference = {}
            for offset in range(0, len(cases), size):
                group = cases[offset:offset + size]
                lengths = requested_lengths(offset, len(group))
                before = counts.copy()
                torch.cuda.synchronize()
                if timing:
                    timing.start()
                start = time.perf_counter()
                outputs = generate([ids for _, ids in group], lengths)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                replays = dict(counts - before)
                rows = []
                for (key, ids), tokens, length in zip(group, outputs, lengths, strict=True):
                    if len(tokens) != length and not args.specpilot_dev:
                        raise RuntimeError(f"Truncated generation for {key}")
                    rows.append(dict(prompt=key, prompt_tokens=len(ids), tokens=tokens, expected_tokens=length))
                    reference[key] = dict(prompt=ids, tokens=tokens, category=categories[key], seconds=seconds if len(group)==1 else None)
                tps = sum(map(len, outputs)) / seconds
                record = dict(engine=engine, full_graph_replays=replays, model=method, repeat=repeat,
                              concurrency=concurrency, gpu=args.gpu, seconds=seconds, output_tps=tps,
                              requests=rows, command=shlex.join(sys.argv))
                if timing:
                    record.update(timing.finish())
                with path.open("a") as f:
                    print(json.dumps(record), file=f)
                print(f"{method} C={concurrency} round={repeat} {tps:.1f} tok/s full graphs={replays}", flush=True)
            if args.phase == "ar" and repeat == 0:
                name = f"ar-c{concurrency}{suffix}.json" if suffix or concurrency != 1 else "ar.json"
                (out / name).write_text(json.dumps(reference))
