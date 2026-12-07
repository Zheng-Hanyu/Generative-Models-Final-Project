"""Full-width tree forward for C1 and uniform packed batches on vLLM V2."""
from dataclasses import replace

import torch
from vllm.forward_context import get_forward_context, override_forward_context


def commit_pointer_offsets(records, device):
    from commit import pointer_tables
    bases = pointer_tables(records, device)
    strides = []
    for kind in ("gdn", "kv"):
        byte_steps = []
        for record in records[0]:
            if record[0] != kind:
                continue
            # Only the pointers addressing packed token rows shift. State
            # slots, previous lengths and model parameters stay row-local.
            moving = {2} if kind == "kv" else {4, 6, 7, 8, 11, 12}
            byte_steps.append([t.stride(0)*t.element_size() if i in moving else 0
                               for i, t in enumerate(record[1:], 1)])
        strides.append(torch.tensor(byte_steps, dtype=torch.int64, device=device))
    return [(base.view(len(records), *step.shape), step) for base, step in zip(bases, strides)]


class TargetGraphs:
    def __init__(self):
        self.entries = {}
        self.replays = 0

    def run(self, verifier, model, original, ids, positions, embeds):
        ctx = get_forward_context()
        # GDN reads two tensors in the custom WY path. Full attention uses
        # the normal vLLM cache write and then the custom paged read. Build
        # a stable copy of every varying input to both halves of this ABI.
        inputs = []
        indices = {}

        def bind(tensor):
            if tensor is None:
                return None
            identity = id(tensor)
            if identity not in indices:
                indices[identity] = len(inputs)
                inputs.append(tensor)
            return indices[identity]

        id_idx, pos_idx, emb_idx = bind(ids), bind(positions), bind(embeds)
        mixer = verifier.ragged_gdn if verifier.requests and verifier.uniform is None else None
        if mixer:
            window_idx = bind(mixer.buffers[2])
            anc_idx = bind(mixer.ancestors)
            offsets_idx = bind(mixer.offsets)
        metadata, groups, lookup = [], [], {}
        for name, meta in ctx.attn_metadata.items():
            identity = id(meta)
            if identity not in lookup:
                fields = (("spec_state_indices_tensor", "num_accepted_tokens")
                          if hasattr(meta, "spec_state_indices_tensor") else
                          (("block_table", "slot_mapping", "seq_lens", "query_start_loc") if mixer
                           else ("block_table", "slot_mapping", "seq_lens")))
                lookup[identity] = len(groups)
                groups.append(tuple((f, bind(getattr(meta, f))) for f in fields))
                metadata.append(meta)
            # Different KV cache groups can have different physical blocks.
        layers = tuple((name, lookup[id(meta)]) for name, meta in ctx.attn_metadata.items())
        slots = tuple((name, bind(t)) for name, t in ctx.slot_mapping.items())
        children = [child for _, child in verifier.requests] or [verifier]
        layout = ("packed", mixer.mixer.n) if mixer else children[0].layout_key
        key = (model, getattr(verifier, "q_mlp_active", False), len(children), layout, verifier.leaf_cols, verifier.pad48,
               id_idx, pos_idx, emb_idx, layers, tuple(groups), slots,
               tuple((tuple(t.shape), t.dtype) for t in inputs))
        entry = self.entries.get(key)
        if entry is None:
            static = [t.clone(memory_format=torch.contiguous_format) for t in inputs]

            def value(index):
                return None if index is None else static[index]

            stable = [replace(meta, **{f: value(i) for f, i in group})
                      for meta, group in zip(metadata, groups, strict=True)]
            capture_ctx = replace(ctx, attn_metadata={name: stable[i] for name, i in layers},
                                  slot_mapping={name: value(i) for name, i in slots})
            graph = torch.cuda.CUDAGraph()
            verifier.capturing_target = True
            if mixer:
                original_buffers = mixer.buffers
                mixer.buffers = (*original_buffers[:2], static[window_idx], *original_buffers[3:])
                mixer.offsets = static[offsets_idx]
                verifier.batch_ancestors = mixer.ancestors = static[anc_idx]
            try:
                with override_forward_context(capture_ctx):
                    original(model, value(id_idx), value(pos_idx), None, value(emb_idx))
                    for child in children:
                        child.layers.clear()
                    with torch.cuda.graph(graph):
                        output = original(model, value(id_idx), value(pos_idx), None, value(emb_idx))
                    records = tuple(tuple(child.layers) for child in children)
                    for child in children:
                        child.layers.clear()
            finally:
                verifier.capturing_target = False
                if mixer:
                    mixer.buffers = original_buffers
                    mixer.offsets = inputs[offsets_idx]
                    verifier.batch_ancestors = mixer.ancestors = inputs[anc_idx]
            packed = None
            if mixer:
                base_offsets = mixer.offsets[:-1].clone()
                packed = (base_offsets, commit_pointer_offsets(records, ids.device if ids is not None else positions.device),
                          children[0].gdn_shape, original_buffers[4:])
            entry = static, graph, output, records, packed
            self.entries[key] = entry
        static, graph, output, records, packed = entry
        torch._foreach_copy_(static, inputs)
        graph.replay()
        self.replays += 1
        for child, row in zip(children, records, strict=True):
            child.layers.extend(row)
        if packed:
            base_offsets, tables, gdn_shape, _ = packed
            delta = (mixer.offsets[:-1]-base_offsets).view(-1, 1, 1)
            verifier.packed_commit_tables = tuple((base + delta * stride).flatten(0, 1) for base,stride in tables)
            for child in children:
                child.gdn_shape = gdn_shape
        verifier.replayed_records = records if verifier.requests else records[0]
        return output
