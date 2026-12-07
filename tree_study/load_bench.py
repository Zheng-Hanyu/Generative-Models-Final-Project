"""SpecPilot closed-loop arrival protocol over vLLM's in-process engine."""
import json
import sys
import time

import torch
from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind


def measure(args, llm, cases, categories, study, replays, root, out, timing=None):
    bench = root / "src/SpecPilot/research/bench"
    sys.path.insert(0, str(bench))
    from bench import load_items, load_stream, steady_throughput

    level, = args.concurrency
    engine = llm.llm_engine
    tokenizer = llm.get_tokenizer()
    items = [dict(id=key, suite=categories[key], turns=[ids]) for key, ids in cases]
    stream = load_stream(items, level, 4)
    warm = load_items([bench / "warmup.jsonl"])
    for item in warm:
        tokens = tokenizer.apply_chat_template([{"role":"user","content":item["turns"][0]}],
                    add_generation_prompt=True, enable_thinking=True, tokenize=True)
        item["turns"] = [list(getattr(tokens, "input_ids", tokens))]

    def run(items, limit, profile=None):
        if study:
            study.start("best", args.budget, args.branching, args.slots)
        params = SamplingParams(temperature=0, max_tokens=limit, detokenize=False,
                                output_kind=RequestOutputKind.FINAL_ONLY)
        pending = iter(items)
        active, rows = {}, []
        torch.cuda.synchronize()
        if profile:
            profile.start()
        start = time.perf_counter()
        def fill():
            while len(active) < level and (item := next(pending, None)) is not None:
                key = item["id"]
                active[key] = time.perf_counter()-start, item
                engine.add_request(key, {"prompt_token_ids":item["turns"][0]}, params)
        fill()
        while active:
            for result in engine.step():
                if result.finished:
                    end = time.perf_counter()-start
                    begin, item = active.pop(result.request_id)
                    tokens = list(result.outputs[0].token_ids)
                    rows.append(dict(prompt=result.request_id, suite=item["suite"],
                                     tokens=tokens, completion_tokens=len(tokens),
                                     t_start=begin, t_end=end, latency_s=end-begin))
            fill()
        torch.cuda.synchronize()
        return rows, time.perf_counter()-start

    run(warm, 128)
    for repeat in range(args.repeat):
        before = replays.copy() if replays is not None else None
        rows, seconds = run(stream, 2048, timing)
        stats = study.metrics() if study else {}
        result = dict(repeat=repeat, gpu=args.gpu, concurrency=level, seconds=seconds,
                      requests=rows, steady=steady_throughput(rows, level), **stats)
        if replays is not None:
            result["full_graph_replays"] = dict(replays-before)
        if timing:
            result.update(timing.finish())
        with (out / f"load-c{level}.jsonl").open("a") as f:
            print(json.dumps(result), file=f)
        rate = sum(r["completion_tokens"] for r in rows)/seconds
        print(f"closed-loop C={level} repeat={repeat} requests={len(rows)} {rate:.1f} tok/s steady={result['steady']}", flush=True)
