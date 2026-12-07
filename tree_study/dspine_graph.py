"""C1 CUDA graph for the draft forward and candidate transition scorer."""
from dataclasses import fields, replace

import torch


def dflash_candidates(spec, states, requests, depth):
    slots = spec.num_speculative_steps
    if depth == slots:
        return spec._prepare_candidates(states, requests)
    indices = spec.sample_indices[:requests*slots].view(requests, slots)[:, :depth]
    hidden = states[indices.reshape(-1)]
    ids, unary = spec.model.compute_candidates(hidden)
    ids = ids.view(requests, depth, spec.top_k)
    return ids, spec._score_candidates(ids, unary.view_as(ids), hidden.view(requests, depth, -1))


class DraftGraph:
    def __init__(self):
        self.entries = {}
        self.fast_scores = None

    def run(self, spec, n, metadata, slots, dp, mode, width, *, dspine=True, fast_mode=None, requests=1, score_depth=None, packed_priority=None):
        from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

        if dp is not None or not metadata or not all(isinstance(x, FlashAttentionMetadata)
                                                     for x in metadata.values()):
            raise ValueError("DSpine draft graph requires TP1 single-request FlashAttention")
        # Group by metadata identity within the call. The attention builder
        # shares a single metadata object across layers of the same kind.
        groups = list({id(m): m for m in metadata.values()}.values())
        group_id = {id(m): i for i, m in enumerate(groups)}
        layout = tuple((name, group_id[id(m)]) for name, m in metadata.items())
        inputs = []
        signatures = []
        varying_fields = []
        max_len = spec.max_model_len
        for m in groups:
            tensors = {}
            constants = []
            for f in fields(m):
                value = getattr(m, f.name)
                if isinstance(value, torch.Tensor):
                    tensors[f.name] = len(inputs)
                    inputs.append(value)
                elif f.name == "max_seq_len":
                    constants.append((f.name, max_len))
                else:
                    constants.append((f.name, value))
            varying_fields.append(tensors)
            signatures.append(tuple(constants))
        slot_names = tuple(slots)
        priority_index = None
        if packed_priority is not None:
            priority_index = len(inputs)
            inputs.append(packed_priority)
        slot_indices = {}
        slot_refs = []
        for name in slot_names:
            tensor = slots[name]
            if id(tensor) not in slot_indices:
                slot_indices[id(tensor)] = len(inputs)
                inputs.append(tensor)
            slot_refs.append(slot_indices[id(tensor)])
        key = (n, requests, width, dspine, fast_mode, score_depth, priority_index, layout, tuple(signatures), slot_names, tuple(slot_refs),
               tuple((tuple(t.shape), t.dtype, tuple(t.stride())) for t in inputs))
        entry = self.entries.get(key)
        if entry is None:
            static = [t.clone() for t in inputs]
            stable_groups = [
                replace(m, **{name: static[i] for name, i in indices.items()},
                        max_seq_len=max_len)
                for m, indices in zip(groups, varying_fields)
            ]
            stable_meta = {name: stable_groups[i] for name, i in layout}
            stable_slots = {name: static[i] for name, i in zip(slot_names, slot_refs)}
            if fast_mode:
                if self.fast_scores is None:
                    from dspine_fast_scores import FastScores
                    self.fast_scores = FastScores(spec)
                self.fast_scores.prepare(spec, fast_mode)
            def forward():
                if priority_index is not None:
                    from rblock import candidates
                    return candidates(spec, static[priority_index], stable_meta, stable_slots)
                states = spec._run_model(n, stable_meta, stable_slots, dp, mode)
                if fast_mode:
                    return self.fast_scores(spec, states, width, fast_mode)
                if not dspine:
                    return dflash_candidates(spec, states, requests, score_depth or spec.num_speculative_steps)
                return spec._prepare_candidates(states, 1, candidate_limit=width,
                                                parent_limit=16)
            forward()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = forward()
            entry = static, graph, result
            self.entries[key] = entry
        static, graph, result = entry
        # Metadata are small. Batch copies into one launch where available.
        torch._foreach_copy_(static, inputs)
        graph.replay()
        return result
