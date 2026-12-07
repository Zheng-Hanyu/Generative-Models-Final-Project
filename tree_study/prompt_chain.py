"""Feed short greedy prompts through known decode rows in the single-process V2 engine."""
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import torch


@dataclass
class Prompt:
    tokens: list
    cursor: int = 0
    device_ids: torch.Tensor | None = None

    def ids(self, device):
        if self.device_ids is None:
            self.device_ids = torch.tensor(self.tokens, device=device)
        return self.device_ids


class PromptChains:
    def __init__(self, concurrency):
        self.concurrency = concurrency
        self.prompts = {}
        self.widths = {}
        self.admissions = self.held = 0

    def install(self):
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.request import ConstantList, TokenBuffer
        add = Scheduler.add_request
        update = Scheduler._update_request_with_output
        finish = Scheduler.finish_requests

        def admit(scheduler, req):
            p = req.sampling_params
            free_threshold = min(4, max(2, (self.concurrency+5)//6))
            if (req.request_id not in scheduler.requests and self.concurrency >= 8
                    and self.concurrency-len(scheduler.running) < free_threshold
                    and 2 <= req.num_prompt_tokens <= 384 and req.prompt_token_ids is not None
                    and not req.has_encoder_inputs and req.prompt_embeds is None and not req.resumable
                    and not req.use_structured_output and p is not None and p.temperature == 0
                    and p.logprobs is None and p.prompt_logprobs is None
                    and p.repetition_penalty == 1 and p.presence_penalty == p.frequency_penalty == 0):
                ids = list(req.prompt_token_ids)
                self.prompts[req.request_id] = Prompt(ids)
                self.admissions += 1
                req.prompt_token_ids = TokenBuffer(ids[:1])
                req._all_token_ids = TokenBuffer(ids[:1])
                req.all_token_ids = ConstantList(req._all_token_ids)
                req.num_prompt_tokens = 1
                req.truncate_block_hashes(scheduler.hash_block_size)
            return add(scheduler, req)

        def outputs(scheduler, req, new_token_ids, is_stale=False):
            item = self.prompts.get(req.request_id)
            if item is not None and not is_stale:
                count = min(len(new_token_ids), len(item.tokens)-1-item.cursor)
                forced = item.tokens[item.cursor+1:item.cursor+1+count]
                if new_token_ids[:count] != forced:
                    i = next(j for j, (a, b) in enumerate(zip(new_token_ids, forced)) if a != b)
                    raise RuntimeError(f"Forced prompt mismatch for {req.request_id} at {item.cursor+1+i} "
                                       f"of {len(item.tokens)}, verified {len(new_token_ids)} rows")
                req._all_token_ids.extend(forced)
                req.prompt_token_ids.extend(forced)
                req.num_prompt_tokens += count
                req.update_block_hashes()
                item.cursor += count
                self.held += count
                new_token_ids = new_token_ids[count:]
                if item.cursor+1 == len(item.tokens):
                    del self.prompts[req.request_id]
            return update(scheduler, req, new_token_ids, is_stale)

        def retire(scheduler, request_ids, finished_status):
            retired = finish(scheduler, request_ids, finished_status)
            for req in retired:
                self.prompts.pop(req.request_id, None)
            return retired

        Scheduler.add_request = admit
        Scheduler._update_request_with_output = outputs
        Scheduler.finish_requests = retire

    @contextmanager
    def predictions(self, runner, batch, verifier):
        rows = []
        for i, req in enumerate(batch.req_ids):
            item = self.prompts.get(req)
            if item is not None:
                a, b = map(int, batch.cu_num_logits_np[i:i+2])
                n = min(b-a, len(item.tokens)-item.cursor-1)
                if n > 0:
                    rows.append((a, item, n))
        if not rows:
            yield
            return
        if verifier.active:
            # Preserve the uniform verifier and its commit graph while other
            # rows decode normally. Only the known prefix overrides argmax.
            forced = [-1] * int(batch.cu_num_logits_np[-1])
            for start, item, n in rows:
                forced[start:start+n] = item.tokens[item.cursor+1:item.cursor+1+n]
            verifier.forced_ids = torch.tensor(forced, device=batch.logits_indices.device)
            try:
                yield
            finally:
                verifier.forced_ids = None
            return
        original = runner.model_state.compute_sample_logits
        def logits(hidden):
            scores = original(hidden)
            for start, item, n in rows:
                ids = item.ids(scores.device)[item.cursor+1:item.cursor+1+n]
                scores[start:start+n].scatter_(1, ids[:, None], 1.e4)
            return scores
        with patch.object(runner.model_state, "compute_sample_logits", logits):
            yield

    def proposals(self, batch, tree):
        self.widths = {}
        for row, req in enumerate(batch.req_ids):
            item = self.prompts.get(req)
            if item is None:
                continue
            a, b = map(int, batch.cu_num_logits_np[row:row+2])
            next_root = item.cursor + (b-a)
            remaining = len(item.tokens) - next_root
            if remaining <= 0:
                continue
            n = min(remaining, tree.tokens.size(1))
            ids = item.ids(tree.tokens.device)
            tree.tokens[row, :n].copy_(ids[next_root:next_root+n])
            depth = torch.arange(n, device=ids.device)
            tree.parents[row, :n].copy_(depth-1)
            tree.depths[row, :n].copy_(depth)
            if n < tree.tokens.size(1):
                self.widths[req] = n-1
