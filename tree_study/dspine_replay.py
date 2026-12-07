"""Replay the final causal decoder layer with an explicit pilot prefix at C1."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pilot(ids, scores, pilot, split, S: tl.constexpr, K: tl.constexpr, FORK: tl.constexpr):
    ranks = tl.arange(0, K)
    parent = 0
    fork = 0
    if FORK:
        least_gap = float("inf")
        for d in range(min(4, S)):
            row = tl.load(scores + (d * K + parent) * K + ranks).to(tl.float32)
            parent = tl.argmax(row, 0)
            gap = tl.max(row, 0) - tl.max(tl.where(ranks != parent, row, -float("inf")), 0)
            fork = tl.where(gap < least_gap, d, fork)
            least_gap = tl.minimum(gap, least_gap)
    tl.store(split, fork)
    parent = 0
    for d in range(S):
        row = tl.load(scores + (d * K + parent) * K + ranks).to(tl.float32)
        best = tl.argmax(row, 0)
        if FORK:
            best = tl.where(d == fork,
                            tl.argmax(tl.where(ranks != best, row, -float("inf")), 0), best)
        tl.store(pilot + d, tl.load(ids + d * K + best))
        parent = best


@triton.jit
def _graft(tokens, parents, depths, ids, scores, pilot, split,
           S: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    ranks = tl.arange(0, K)
    ni = tl.arange(0, N)
    tree_tokens = tl.load(tokens + ni)
    tree_parents = tl.load(parents + ni)
    fork = tl.load(split)
    rank = 0
    node = 0
    new_path = False
    cut = N
    for d in range(S):
        candidates = tl.load(ids + d * K + ranks)
        row = tl.load(scores + (d * K + rank) * K + ranks)
        best = tl.argmax(row, 0)
        forced = tl.load(pilot + d)
        token = tl.where(d <= fork, forced, tl.sum(tl.where(ranks == best, candidates, 0), 0))
        known = tl.max(tl.where(candidates == token, ranks, -1), 0)
        rank = tl.maximum(0, known)
        child = tl.max(tl.where((tree_tokens == token) & (tree_parents == node), ni, -1), 0)
        begin = (child < 0) & ~new_path
        # Replace only the least-prioritized nodes after the divergence.
        cut = tl.where(begin, tl.maximum(node + 1, N - tl.minimum(8, S - d)), cut)
        new_path = new_path | begin
        write = new_path & (cut < N)
        tl.store(tokens + cut, token, write)
        tl.store(parents + cut, node, write)
        tl.store(depths + cut, d + 1, write)
        node = tl.where(new_path, cut, child)
        cut += write.to(tl.int32)


class FinalLayerReplay:
    def __init__(self, backbone):
        self.backbone = backbone
        self.index = len(backbone.layers) - 2
        self.enabled = False
        self.state = None
        backbone.injection.register_forward_hook(self.save)

    def save(self, module, args, output):
        if self.enabled and args[0] == self.index:
            self.state = args[1], output

    def run(self, spec, ids, scores, metadata, mapping, dp_tokens, mode, fork):
        from vllm.forward_context import BatchDescriptor, set_forward_context

        b, steps, k = ids.shape
        assert b == 1 and k == triton.next_power_of_2(k)
        pilot = torch.empty_like(ids[:, :, 0], memory_format=torch.contiguous_format)
        split = torch.empty((), dtype=torch.int32, device=ids.device)
        _pilot[(1,)](ids, scores.contiguous(), pilot, split, steps, k, fork)
        raw, original = self.state
        self.state = None
        n = raw.size(0)
        model = self.backbone
        injection = model.injection
        anchor = spec.input_buffers.input_ids[:1].view(1, 1)
        features = injection.token_features(model.transfer_codebook,
                                            torch.cat((anchor, pilot[:, :-1]), dim=1))
        raw = raw.view(b, steps + 1, -1)
        receivers = raw[:, 1:]
        def replace_write(layer, states):
            return injection.write(layer, states, injection.project(layer, states), features)
        # Only query slots are overwritten in the draft cache. The target KV
        # and its accepted prefix are untouched by this second final-layer pass.
        corrected = replace_write(self.index, receivers)
        combined = torch.cat((raw[:, :1], corrected), dim=1).view_as(original)
        with set_forward_context(metadata, spec.vllm_config, num_tokens=n,
                                 cudagraph_runtime_mode=mode, num_tokens_across_dp=dp_tokens,
                                 slot_mapping=mapping, batch_descriptor=BatchDescriptor(num_tokens=n),
                                 is_padding=spec.input_buffers.is_padding[:n]):
            h, residual = model.layers[-1](positions=spec.input_buffers.positions[:n],
                                           hidden_states=combined, residual=None)
        pre = h + residual
        out = replace_write(self.index + 1, pre.view(b, steps + 1, -1)[:, 1:])
        hidden = model.norm(torch.cat((pre[:1].view(b, 1, -1), out), dim=1).view_as(pre))
        return spec._prepare_candidates((hidden, pre), b, candidate_limit=k, parent_limit=16), pilot, split

    @staticmethod
    def graft(tree, updated, pilot, split):
        ids, scores = updated
        n = tree.tokens.size(1)
        assert n == triton.next_power_of_2(n)
        _graft[(1,)](tree.tokens, tree.parents, tree.depths, ids, scores.contiguous(),
                     pilot, split, ids.size(1), ids.size(2), n)
