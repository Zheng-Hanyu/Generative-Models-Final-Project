"""C1 two-level verification with vLLM draft KV and a single exact commit."""
import os

import torch
import triton
import triton.language as tl
from vllm.forward_context import get_forward_context
from vllm.v1.worker.workspace import use_workspace_lane

from commit import _select
from trees import Tree


@triton.jit
def _compose(Chain, Count, Tokens, Parents, Depths, OutIds, OutParents, OutDepths,
             N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    count = tl.load(Count)
    sub = tl.maximum(i-count, 0)
    chain = i < count
    tok = tl.where(chain, tl.load(Chain+i, i<N, 0), tl.load(Tokens+sub, sub<N, 0))
    par = tl.where(chain, i-1, tl.load(Parents+sub, sub<N, -1)+count)
    dep = tl.where(chain, i, tl.load(Depths+sub, sub<N, 0)+count)
    tl.store(OutIds+i, tok, i<N)
    tl.store(OutParents+i, par, i<N)
    tl.store(OutDepths+i, dep, i<N)


class TwoLevel:
    def __init__(self, study, propose):
        self.study = study
        self.propose = propose
        self.steps = 0
        self.nvfp4 = os.getenv("TREE_Q_NVFP4") == "1"
        self.weight_only = os.getenv("TREE_Q_W4A16") == "1"
        self.handoffs = {}
        self.graph_handoff = os.getenv("TREE_TLV_HANDOFF_GRAPH") == "1"
        self.shortlist = os.getenv("TREE_Q_SHORTLIST") == "1"
        self.head = None

    def _prepare(self, features, aux, tokens, parents, request):
        runner, v = self.runner, self.study.verifier
        spec, n = runner.speculator, tokens.shape[-1]
        if self.shortlist:
            if self.head is None:
                from dflash_fp8 import calibrated_head
                model = runner.model_state.model
                language = getattr(model, "language_model", model)
                self.head, self.vocab_ids = calibrated_head(language.lm_head, language.logits_processor.org_vocab_size)
            pred = self.vocab_ids[v.argmax(self.head.apply(None, features)).long()]
        else:
            pred = v.greedy_head(runner, features)
        path = torch.empty(n, device=pred.device, dtype=torch.long)
        emitted = torch.empty_like(path)
        count = torch.empty(1, device=pred.device, dtype=torch.int32)
        rejected = torch.empty_like(count)
        _select[(1,)](tokens, parents, pred, path, emitted, count, rejected,
                      n, triton.next_power_of_2(n), n)
        # All transient draft queries must fit in the rows already reserved
        # by this vLLM scheduler step, including its bonus anchor.
        count = count.clamp_max(n-spec.num_query_per_req)
        chain = tokens[0].index_select(0, path)
        bonus = emitted.index_select(0, count.long()-1)
        last = runner.req_states.last_sampled_tokens.flatten().scatter(
            0, request.long(), bonus.to(runner.req_states.last_sampled_tokens.dtype))
        return chain, count, n-count, last, [h.index_select(0, path) for h in aux]

    def refine(self, output):
        study = self.study
        v, runner = study.verifier, self.runner
        batch, spec, n = v.target_batch, runner.speculator, v.n
        features, aux = output
        if not aux:
            raise ValueError("The second DFlash2 draft requires the target's auxiliary features")
        inputs = (v.tree.tokens, v.tree.parents, batch.idx_mapping[:1])
        if self.graph_handoff:
            # The producer graph owns its target features. Capture reads from
            # those fixed buffers directly and stage only scheduler inputs.
            key = tuple(h.data_ptr() for h in (features, *aux)), n
            entry = self.handoffs.get(key)
            if entry is None:
                static = [t.clone() for t in inputs]
                self._prepare(features, aux, *static)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    prepared = self._prepare(features, aux, *static)
                entry = static, graph, prepared
                self.handoffs[key] = entry
            static, graph, prepared = entry
            torch._foreach_copy_(static, inputs)
            graph.replay()
        else:
            prepared = self._prepare(features, aux, *inputs)
        chain, count, rejected, last, taps = prepared
        ctx = get_forward_context()
        previous = study.tree, study.current
        v.active = False
        try:
            with use_workspace_lane(runner._draft_workspace_lane):
                self.propose(spec, batch, ctx.attn_metadata, ctx.slot_mapping,
                             features, taps,
                             count, rejected, last, runner.req_states.next_prefill_tokens,
                             runner.sampler.sampling_states.temperature.gpu, runner.sampler.sampling_states.seeds.gpu)
            sub = study.tree
        finally:
            study.tree, study.current = previous
            v.active = True
        out = Tree(*(torch.empty_like(sub.tokens) for _ in range(3)))
        _compose[(1,)](chain, count, sub.tokens, sub.parents, sub.depths,
                       out.tokens, out.parents, out.depths, n, triton.next_power_of_2(n))
        v.begin_request(n, v.prefix, out)
        self.steps += 1
        return out.tokens[0]
