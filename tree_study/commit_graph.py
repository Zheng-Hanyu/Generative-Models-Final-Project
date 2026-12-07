"""Replay TP1 greedy sampling, tree selection and all cache commits as one graph."""
import torch
from commit import pointer_tables, select_and_commit_batch
from trees import Tree
from vllm.v1.worker.gpu.sample.output import SamplerOutput


class CommitGraphs:
    def __init__(self, argmax):
        self.entries = {}
        self.argmax = argmax
        self.replays = 0

    def run(self, v, runner, hidden, batch):
        children = [child for _, child in v.requests]
        first = children[0] if children else v
        if children:
            if v.batch_tree is None:
                tokens = torch.cat([c.tree.tokens for c in children])
                parents = torch.cat([c.tree.parents for c in children])
            else:
                tokens, parents = v.batch_tree.tokens, v.batch_tree.parents
            window = v.uniform[2]
            records = v.replayed_records
        else:
            tokens, parents = v.tree.tokens, v.tree.parents
            window, records = v.window, [v.replayed_records]
        forced = getattr(v, "forced_ids", None)
        inputs = (hidden, batch.logits_indices, tokens, parents) + (() if forced is None else (forced,))
        key = id(v.replayed_records), tuple((t.shape, t.dtype) for t in inputs)
        entry = self.entries.get(key)
        if entry is None:
            static = [t.clone() for t in inputs]
            features, indices, tokens, parents = static[:4]
            known = static[4] if forced is not None else None
            tree = Tree(tokens, parents, first.depth)
            tables = pointer_tables(records, hidden.device)
            n, state_shape, path_width = first.n, first.gdn_shape, first.max_path

            def sample():
                pred = v.greedy_head(runner, features[indices])
                if known is not None:
                    pred = torch.where(known >= 0, known, pred)
                return select_and_commit_batch(tree, n, pred, window,
                                               records, state_shape, path_width, tables)

            # Warm with this real batch. Return the resulting commit directly,
            # so each scheduler step advances the recurrent state exactly once.
            result = sample()
            self.entries[key] = static, sample, None, None
        else:
            static, sample, graph, result = entry
            torch._foreach_copy_(static, inputs)
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = sample()
                # The captured Triton commit reads device pointer tables from
                # the closure. CUDA graphs do not own their input allocations.
                self.entries[key] = static, sample, graph, result
            graph.replay()
            self.replays += 1
        path, out, count, rejected = result
        if runner.vllm_config.scheduler_config.async_scheduling:
            # Sampling output may still be on the D2H stream at the next replay.
            out, count, rejected = out.clone(), count.clone(), rejected.clone()
        if children:
            v.uniform_path = path, first.n
            for child in children:
                child.layers.clear()
                child.active = False
            v.requests = []
            v.uniform = None
        else:
            v.path = path[0]
            v.layers.clear()
        v.active = False
        return SamplerOutput(out, None, None, count, rejected), count, rejected
