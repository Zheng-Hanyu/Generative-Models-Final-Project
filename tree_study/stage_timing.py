"""Shared CUDA-event boundaries for the native chain and tree benchmarks."""

from collections import defaultdict
from functools import wraps

import torch


def stamp():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


class StageTiming:
    def __init__(self):
        self.intervals = None
        self.target_start = None

    def start(self):
        self.intervals = defaultdict(list)
        self.target_start = None

    def finish(self):
        # The caller synchronizes the device before collecting the interval sums.
        result = {
            key: sum(begin.elapsed_time(end) for begin, end in intervals)
            for key, intervals in self.intervals.items()
        }
        self.intervals = None
        return {"paired_stage_ms": result}

    def install(self):
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

        execute_model = GPUModelRunner.execute_model
        sample = GPUModelRunner.sample
        propose = DFlashSpeculator.propose

        @wraps(execute_model)
        def execute(runner, scheduler_output, *args, **kwargs):
            if self.intervals is not None:
                dummy_run = args[1] if len(args) > 1 else kwargs.get("dummy_run", False)
                self.target_start = None if dummy_run else stamp()
            return execute_model(runner, scheduler_output, *args, **kwargs)

        @wraps(sample)
        def sample_tokens(runner, hidden_states, input_batch, grammar_output):
            start = self.target_start
            if self.intervals is None or start is None:
                return sample(runner, hidden_states, input_batch, grammar_output)
            self.target_start = None
            sample_start = stamp()
            result = sample(runner, hidden_states, input_batch, grammar_output)
            end = stamp()
            kind = "prefill_or_mixed" if input_batch.has_prefill else "decode"
            self.intervals[f"{kind}_target"].append((start, sample_start))
            self.intervals[f"{kind}_sample"].append((sample_start, end))
            return result

        @wraps(propose)
        def draft(speculator, *args, **kwargs):
            if self.intervals is None:
                return propose(speculator, *args, **kwargs)
            start = stamp()
            result = propose(speculator, *args, **kwargs)
            self.intervals["proposal"].append((start, stamp()))
            return result

        GPUModelRunner.execute_model = execute
        GPUModelRunner.sample = sample_tokens
        DFlashSpeculator.propose = draft
