"""Process-local instrumentation for the pinned vLLM V2 worker, TP=1, eager, synchronous scheduling."""

import copy
import os

import torch
from trees import Tree, build


def event():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


class Study:
    def __init__(self, slots=7, capacity=None, concurrency=1):
        self.slots = slots
        self.concurrency = concurrency
        self.capacity = capacity or slots
        self.adaptive_tree = False
        self.graphs = {}
        self.detailed = os.getenv("TREE_TELEMETRY") == "1"
        from packed import PackedVerifier

        self.verifier = PackedVerifier()
        self.start("off", 8, 1, 7)

    def start(self, mode, budget, branching, depth):
        self.mode, self.budget, self.branching, self.depth = (
            mode,
            budget,
            branching,
            depth,
        )
        self.verifier.max_depth = depth
        self.tree = None
        self.verifier.active = False
        self.verifier.path = None
        self.pending = {}
        self.verifier.paths_to_pack = []
        self.verifier.uniform_path = None
        self.batch_sizes = {}
        self.native_steps = 0
        self.uniform_steps = 0
        self.tree_round = False
        self.width = None
        self.proposal_widths = {}
        self.events = {k: [] for k in ("draft", "build", "verify")}
        if self.detailed:
            self.events.update(prefill=[], target_forward=[], sample_commit=[])
        self.rounds = []
        self.current = None
        self.verify_start = None

    def metrics(self):
        torch.cuda.synchronize()
        if self.rounds:
            counts = iter(torch.cat([r["committed"] for r in self.rounds]).tolist())
            for metrics in self.rounds:
                metrics["committed"] = sum(
                    next(counts) for _ in range(metrics["requests"])
                )
        return {
            "rounds": self.rounds,
            "proposal_widths": self.proposal_widths,
            "tree_batch_sizes": self.batch_sizes,
            "native_speculative_steps": self.native_steps,
            "uniform_tree_steps": self.uniform_steps,
            "stage_ms": {
                k: sum(a.elapsed_time(b) for a, b in v) for k, v in self.events.items()
            },
        }

    def install(self):
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
        from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
        from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler

        original_sample = GPUModelRunner.sample
        original_execute = GPUModelRunner.execute_model
        original_propose = DFlashSpeculator.propose
        original_set = DraftTokensHandler.set_draft_tokens
        original_prepare = GPUModelRunner.prepare_attn
        original_discard = DraftTokensHandler.discard
        original_init = DFlashSpeculator.__init__
        original_df = DFlash2Speculator._generate_draft

        def init(spec, vllm_config, device):
            config = copy.copy(vllm_config)
            config.speculative_config = copy.copy(config.speculative_config)
            config.speculative_config.num_speculative_tokens = self.slots
            original_init(spec, config, device)

        def prepare(runner, input_batch):
            result = original_prepare(runner, input_batch)
            self.tree_round = False
            self.verifier.target_batch = input_batch
            self.verifier.norm_segments = None
            if input_batch.num_reqs > 1:
                offsets = input_batch.cu_num_logits_np
                self.verifier.projection_splits = {
                    int(offsets[-1]): tuple(map(int, offsets[1:] - offsets[:-1])),
                    input_batch.num_tokens: tuple(
                        map(int, input_batch.num_scheduled_tokens)
                    ),
                }
            if (
                input_batch.num_draft_tokens
                and not input_batch.has_structured_output_reqs
            ):
                proposals = [self.pending.pop(req, None) for req in input_batch.req_ids]
                widths = input_batch.num_draft_tokens_per_req
                if not input_batch.has_prefill and all(
                    tree is not None
                    and 0 < drafts < tree.tokens.shape[1]
                    and scheduled == drafts + 1
                    for tree, drafts, scheduled in zip(
                        proposals, widths, input_batch.num_scheduled_tokens
                    )
                ):
                    self.verifier.begin_batch(input_batch, proposals)
                    self.tree_round = True
                    self.uniform_steps += self.verifier.uniform is not None
                    size = input_batch.num_reqs
                    self.batch_sizes[size] = self.batch_sizes.get(size, 0) + 1
                elif any(tree is not None for tree in proposals):
                    # The native greedy sampler accepts a linear prefix only if
                    # every token agrees with its sequential target prediction.
                    self.native_steps += 1
            return result

        def execute(runner, *args, **kwargs):
            if self.mode != "off" and self.current is not None:
                self.verify_start = event()
            elif self.detailed and self.mode != "off":
                self.prefill_start = event()
            return original_execute(runner, *args, **kwargs)

        def sample(runner, hidden, batch, grammar):
            detailed = self.detailed and self.mode != "off"
            if detailed:
                forward_end = event()
            if self.verifier.active:
                result = self.verifier.accept(runner, hidden, batch)
            else:
                result = original_sample(runner, hidden, batch, grammar)
            self.verifier.target_batch = None
            if detailed:
                if self.current is None:
                    self.events["prefill"].append((self.prefill_start, event()))
                else:
                    self.events["target_forward"].append(
                        (self.verify_start, forward_end)
                    )
                    self.events["sample_commit"].append((forward_end, event()))
            if self.mode == "off" or self.current is None:
                return result
            self.events["verify"].append((self.verify_start, event()))
            _, count, _ = result
            self.current["steps"] += 1
            self.current["verified_inputs"] += int(batch.num_tokens)
            self.current["committed"] = count
            self.current["requests"] = batch.num_reqs
            self.current["tree"] = self.tree_round
            self.rounds.append(self.current)
            self.current = self.tree = None
            return result

        def record_lattice(ids, edges, anchor):
            start = event()
            budget = self.budget
            if self.adaptive_tree:
                # Use the active batch that produces these proposals. A common
                # width keeps the next verifier step eligible for graph replay.
                budget = min(budget, 32 if ids.shape[0] == 1 else 16)
            key = (self.mode, budget, self.branching, self.depth)
            # Multi-request proposals may outlive this step if the scheduler
            # temporarily leaves a request unscheduled.
            if ids.shape[0] == 1 and os.getenv("TREE_CUDA_GRAPH", "1") == "1":
                if key not in self.graphs:
                    buffers = tuple(t.clone() for t in (ids, edges, anchor))
                    build(*buffers, *key)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = build(*buffers, *key)
                    self.graphs[key] = (buffers, graph, output)
                buffers, graph, nodes = self.graphs[key]
                for dst, src in zip(buffers, (ids, edges, anchor)):
                    dst.copy_(src)
                graph.replay()
            else:
                nodes = build(ids, edges, anchor, *key)
            self.tree = nodes
            self.events["build"].append((start, event()))
            self.current = {
                "nodes": nodes.tokens.size(1),
                "steps": 0,
                "verified_inputs": 0,
                "committed": 0,
            }

        def df(
            spec,
            num_reqs,
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        ):
            if self.mode == "off":
                return original_df(
                    spec,
                    num_reqs,
                    num_tokens_padded,
                    attn_metadata,
                    slot_mappings,
                    num_tokens_across_dp,
                    cudagraph_runtime_mode,
                )
            last = spec._run_model(
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )
            n = spec.num_speculative_steps
            h = last[spec.sample_indices[: num_reqs * n]].reshape(num_reqs, n, -1)
            ids, unary = spec.model.compute_candidates(h.flatten(0, 1))
            ids = ids.reshape(num_reqs, n, spec.top_k)
            scores = spec._score_candidates(ids, unary.reshape_as(ids), h)
            query_width = spec.num_query_per_req
            anchor = spec.input_buffers.input_ids[
                : num_reqs * query_width : query_width
            ]
            record_lattice(ids, scores.float().log_softmax(-1), anchor)

        def propose(spec, input_batch, *args, **kwargs):
            batch = input_batch

            def pad(tensor):
                return torch.nn.functional.pad(
                    tensor, (0, self.capacity - tensor.size(1)), value=0
                )

            if self.mode == "off" or kwargs.get("dummy_run"):
                native = original_propose(spec, batch, *args, **kwargs)
                self.width = native.size(1)
                return pad(native)
            self.current = self.tree = None
            start = event()
            path = self.verifier.path
            if path is not None:
                # Stock proposer consumes accepted target features at the front.
                # Gather into temporaries so source rows survive overlaps.
                aux = args[3]
                for features in aux or [args[2]]:
                    features[: path.numel()].copy_(features.index_select(0, path))
                self.verifier.path = None
            if self.verifier.uniform_path is not None:
                paths, width = self.verifier.uniform_path
                rows, kept = paths.shape
                for features in args[3] or [args[2]]:
                    view = features[: rows * width].reshape(
                        rows, width, features.size(-1)
                    )
                    indices = paths[..., None].expand(-1, -1, view.size(-1))
                    view[:, :kept].copy_(view.gather(1, indices))
                self.verifier.uniform_path = None
            if self.verifier.paths_to_pack:
                paths = self.verifier.paths_to_pack
                for features in args[3] or [args[2]]:
                    for offset, local_path in paths:
                        features[offset : offset + local_path.numel()].copy_(
                            features.index_select(0, local_path + offset)
                        )
                self.verifier.paths_to_pack = []
            num_builds = len(self.events["build"])
            draft = original_propose(spec, batch, *args, **kwargs)
            end = event()
            if kwargs.get("num_speculative_tokens") == 0:
                self.width = 0
                self.events["draft"].append((start, end))
                return pad(draft)
            draft = self.tree.tokens[:, 1:]
            self.width = draft.size(1)
            self.proposal_widths[self.width + 1] = (
                self.proposal_widths.get(self.width + 1, 0) + 1
            )
            if self.tree is not None:
                for row, req in enumerate(batch.req_ids):
                    # The single-request builder reuses its CUDA graph output.
                    tensors = (self.tree.tokens, self.tree.parents, self.tree.depths)
                    pieces = [t[row : row + 1] for t in tensors]
                    if self.concurrency > 1 and batch.num_reqs == 1:
                        pieces = [t.clone() for t in pieces]
                    self.pending[req] = Tree(*pieces)
            # Split at the build interval to avoid double-counting GPU timeline.
            if len(self.events["build"]) > num_builds:
                a, b = self.events["build"][-1]
                self.events["draft"].extend([(start, a), (b, end)])
            else:
                self.events["draft"].append((start, end))
            return pad(draft)

        def publish(handler, batch, drafts):
            if self.width is not None:
                drafts = drafts[:, : self.width]
            return original_set(handler, batch, drafts)

        def discard(handler, req):
            self.pending.pop(req, None)
            return original_discard(handler, req)

        GPUModelRunner.execute_model = execute
        GPUModelRunner.prepare_attn = prepare
        DFlashSpeculator.__init__ = init
        GPUModelRunner.sample = sample
        DFlash2Speculator._generate_draft = df
        DFlashSpeculator.propose = propose
        DraftTokensHandler.set_draft_tokens = publish
        DraftTokensHandler.discard = discard
        self.verifier.install()
