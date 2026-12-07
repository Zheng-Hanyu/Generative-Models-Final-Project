"""Process-local instrumentation for the pinned vLLM V2 worker, TP=1, eager, synchronous scheduling."""

import copy
from contextlib import nullcontext
import math
import os
from collections import defaultdict
from pathlib import Path

import torch
from trees import Tree, build


def event():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


class Study:
    def __init__(
        self, slots=7, capacity=None, concurrency=1, score_policy="conditional",
        transition_top_k=None,
    ):
        self.score_policy = score_policy
        self.penultimate_repair = None
        self.final_replay = None
        self.draft_graph = None
        self.draft_fp8 = None
        self.draft_fp8_ready = False
        self.request_calibration = None
        self.transition_top_k = transition_top_k
        self.slots = slots
        self.concurrency = concurrency
        self.capacity = capacity or slots
        self.adaptive_tree = False
        self.batch_node_budget = None
        self.ragged_budget = False
        self.graphs = {}
        self.detailed = os.getenv("TREE_TELEMETRY") == "1"
        self.prompt_chains = None
        if os.getenv("TREE_PROMPT_CHAIN") == "1":
            from prompt_chain import PromptChains
            self.prompt_chains = PromptChains(concurrency)
        from packed import PackedVerifier

        self.verifier = PackedVerifier()
        if os.getenv("TREE_DEPTH_DIAGNOSTICS") == "1":
            self.verifier.tree_observer = self.observe_tree
        self.trace_branch_fit = os.getenv("TREE_COLLECT_BRANCH_FIT") == "1"
        self.branch_tables = {}
        self.suffix_memory = None
        self.semantic_mode = os.getenv("TREE_SEMANTIC_PROBE", "")
        self.semantic = None
        self.trace_first_miss = os.getenv("TREE_FIRST_MISS") == "1"
        if self.trace_first_miss or self.trace_branch_fit or self.semantic_mode:
            self.verifier.first_miss_observer = self.observe_first_miss
        self.start("off", 8, 1, 7)

    def start(self, mode, budget, branching, depth):
        self.mode, self.budget, self.branching, self.depth = (
            mode,
            budget,
            branching,
            depth,
        )
        self.verifier.max_depth = budget-1 if os.getenv("TREE_TWO_LEVEL") == "1" else depth
        self.tree = None
        self.verifier.active = False
        self.verifier.path = None
        self.pending = {}
        self.proposal_batch = None
        self.verifier.paths_to_pack = []
        self.verifier.uniform_path = None
        self.batch_sizes = {}
        self.native_steps = 0
        self.native_prefill_replays = 0
        self.packed_draft_steps = 0
        if self.prompt_chains:
            self.prompt_chains.admissions = self.prompt_chains.held = 0
        self.uniform_steps = 0
        self.tree_round = False
        self.width = None
        self.proposal_widths = {}
        self.events = {k: [] for k in ("draft", "build", "verify")}
        if self.detailed:
            self.events.update(prefill=[], target_forward=[], sample_commit=[])
        self.rounds = []
        if self.request_calibration is not None:
            self.request_calibration.request = None
            self.request_calibration.last = None
        self.observed_trees = []
        self.first_misses = []
        self.branch_fit_stats = []
        if self.semantic is not None:
            self.semantic.records.clear()
        if self.suffix_memory is not None:
            self.suffix_memory.request = None
        self.last_lattice = None
        self.current = None
        self.verify_start = None

    def observe_first_miss(self, tree, width, pred):
        from dspine_miss import locate
        if self.last_lattice is not None and width == tree.tokens.size(1):
            if self.trace_first_miss:
                self.first_misses.append(locate(*self.last_lattice, tree, pred, self.branching))
            if self.semantic_mode:
                self.semantic.observe(self.last_lattice, tree, pred)
            if self.trace_branch_fit or self.semantic_mode == "fit":
                from dspine_branch_fit import observe
                self.branch_fit_stats.append(observe(self.last_lattice, tree, pred,
                                                     only_reached=self.semantic_mode == "fit"))

    def observe_tree(self, tree, width, pred):
        rows = torch.stack(
            (tree.tokens[0, :width], tree.parents[0, :width], tree.depths[0, :width], pred),
            dim=-1,
        )
        self.observed_trees.append(rows)

    def depth_diagnostics(self):
        groups = defaultdict(lambda: [0, 0, 0, 0])
        if not self.observed_trees:
            return {}
        sizes = [tree.size(0) for tree in self.observed_trees]
        nodes = iter(torch.cat(self.observed_trees).tolist())
        for size in sizes:
            rows = [next(nodes) for _ in range(size)]
            ages = [0]
            visited = [True]
            expanded = set()
            same_row = defaultdict(list)
            for token, parent, depth, target_next in rows[1:]:
                same_row[(depth, token)].append(target_next)
                greedy_child = parent not in expanded
                expanded.add(parent)
                parent_age = ages[parent]
                ages.append(parent_age + 1 if parent_age else int(not greedy_child))
                hit = token == rows[parent][3]
                visited.append(visited[parent] and hit)
                depth_range = "1-3" if depth <= 3 else "4-7" if depth <= 7 else "8+"
                age_range = "0" if parent_age == 0 else "1" if parent_age == 1 else "2+"
                rank = "top1" if greedy_child else "alt"
                counts = groups[f"{depth_range}/{age_range}/{rank}"]
                counts[0] += 1
                counts[1] += int(hit)
                counts[2] += int(visited[parent])
                counts[3] += int(visited[-1])
            for (depth, _), target_next in same_row.items():
                if len(target_next) < 2:
                    continue
                depth_range = "1-3" if depth <= 3 else "4-7" if depth <= 7 else "8+"
                counts = groups[f"{depth_range}/same-row/collision"]
                counts[0] += 1
                counts[1] += len(set(target_next)) > 1
                counts[2] += len(target_next)
        return dict(groups)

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
            "tree_depth_diagnostics": self.depth_diagnostics(),
            "semantic_probe": (self.semantic.finish(self.semantic_mode, Path(os.environ["TREE_RUN_DIR"]))
                               if self.semantic_mode and self.semantic is not None else {}),
            "branch_fit_stats": (torch.stack(self.branch_fit_stats).sum(0).tolist()
                                 if self.branch_fit_stats else []),
            "first_misses": torch.stack(self.first_misses).tolist() if self.first_misses else [],
            "proposal_widths": self.proposal_widths,
            "tree_batch_sizes": self.batch_sizes,
            "native_speculative_steps": self.native_steps,
            "native_prefill_graph_steps": self.native_prefill_replays,
            "packed_draft_steps": getattr(self, "packed_draft_steps", 0),
            "prompt_chain_admissions": self.prompt_chains.admissions if self.prompt_chains else 0,
            "prompt_chain_tokens_held": self.prompt_chains.held if self.prompt_chains else 0,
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
        if self.prompt_chains:
            self.prompt_chains.install()
        original_execute = GPUModelRunner.execute_model
        original_propose = DFlashSpeculator.propose
        original_store = DFlashSpeculator._store_hidden_states
        fuse_features = os.getenv("TREE_FUSED_FEATURE_PACK") == "1"

        def store_features(spec, num_tokens, last, aux, num_graph_tokens=0):
            layout = getattr(spec, "_tree_feature_layout", None)
            if layout is None:
                return original_store(spec, num_tokens, last, aux, num_graph_tokens)
            from feature_pack import pack
            paths, width = layout
            split = min(num_tokens, num_graph_tokens) if spec._aux_staging is not None else 0
            if split:
                pack(aux, paths, width, 0, split, spec._aux_staging[:split])
            if split < num_tokens:
                combined = spec.model.combine_hidden_states(pack(aux, paths, width, split, num_tokens))
                spec.hidden_states[split:num_tokens].copy_(combined)
        original_set = DraftTokensHandler.set_draft_tokens
        original_prepare = GPUModelRunner.prepare_attn
        original_discard = DraftTokensHandler.discard
        original_init = DFlashSpeculator.__init__
        original_df = DFlash2Speculator._generate_draft
        native_prefill = os.getenv("TREE_NATIVE_PREFILL_GRAPH") == "1"
        if native_prefill:
            from vllm.config.compilation import CUDAGraphMode
            from vllm.v1.worker.gpu import model_runner as runner_module
            original_dispatch = runner_module.dispatch_cg_and_sync_dp
            init_draft_graph = DFlashSpeculator.init_cudagraph_manager

            def dispatch(*args, **kwargs):
                if getattr(self, "custom_target_step", False):
                    kwargs["need_eager"] = True
                result = original_dispatch(*args, **kwargs)
                if getattr(self, "measured_target_step", False) and result[0].cg_mode != CUDAGraphMode.NONE:
                    self.native_prefill_replays += 1
                return result

            def init_tree_draft(spec, cudagraph_mode):
                # The custom proposer selects trees after this model call.
                # Its own capture includes the candidate transition head.
                return init_draft_graph(spec, CUDAGraphMode.NONE)

            runner_module.dispatch_cg_and_sync_dp = dispatch
            DFlashSpeculator.init_cudagraph_manager = init_tree_draft
        proposal_graph_sizes = (range(1, 25) if os.getenv("TREE_ALL_PROPOSAL_GRAPHS") == "1"
                                else (1, 4, 8, 16, 20, 24))
        if os.getenv("TREE_TWO_LEVEL") == "1":
            from two_level import TwoLevel
            self.verifier.two_level = TwoLevel(self, original_propose)

        def init(spec, vllm_config, device):
            config = copy.copy(vllm_config)
            config.speculative_config = copy.copy(config.speculative_config)
            config.speculative_config.num_speculative_tokens = self.slots
            original_init(spec, config, device)

        def prepare(runner, input_batch):
            if getattr(self.verifier, "two_level", None) is not None:
                self.verifier.two_level.runner = runner
            result = original_prepare(runner, input_batch)
            if self.score_policy.startswith("graph-online") and self.mode != "off":
                if self.request_calibration is None:
                    from dspine_calibration import RequestCalibration
                    self.request_calibration = RequestCalibration()
                self.request_calibration.begin(input_batch.req_ids[0], input_batch.idx_mapping.device)
                self.verifier.calibration_observer = self.request_calibration.observe
            else:
                self.verifier.calibration_observer = None
            if self.score_policy.startswith("graph-fast-mem") and self.mode != "off":
                from dspine_suffix_memory import SuffixMemory
                if self.suffix_memory is None:
                    self.suffix_memory = SuffixMemory(input_batch.idx_mapping.device)
                order = int(self.score_policy[len("graph-fast-mem")])
                self.suffix_memory.begin(input_batch.req_ids[0], order)
                self.verifier.calibration_observer = self.suffix_memory.observe
            if self.score_policy.startswith("lookup-"):
                self.lookup_state = runner.req_states, input_batch.idx_mapping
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
                    source = None
                    if self.proposal_batch is not None and self.proposal_batch[0] == tuple(input_batch.req_ids):
                        source = self.proposal_batch[1]
                    self.verifier.begin_batch(input_batch, proposals, source)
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
            if native_prefill:
                output = args[0] if args else kwargs["scheduler_output"]
                self.measured_target_step = self.mode not in ("off", "native") and not kwargs.get("dummy_run")
                self.custom_target_step = (self.measured_target_step and bool(output.scheduled_spec_decode_tokens)
                                           and all(req in self.pending for req in output.num_scheduled_tokens))
            if self.mode != "off" and self.current is not None:
                self.verify_start = event()
            elif self.detailed and self.mode != "off":
                self.prefill_start = event()
            try:
                return original_execute(runner, *args, **kwargs)
            finally:
                if native_prefill:
                    self.custom_target_step = self.measured_target_step = False

        def sample(runner, hidden, batch, grammar):
            detailed = self.detailed and self.mode != "off"
            if detailed:
                forward_end = event()
            forced = (self.prompt_chains.predictions(runner, batch, self.verifier)
                      if self.prompt_chains and self.prompt_chains.prompts else nullcontext())
            with forced:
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
            self.current["committed"] = count.clone() if self.verifier.commit_graphs else count
            self.current["requests"] = batch.num_reqs
            self.current["tree"] = self.tree_round
            self.rounds.append(self.current)
            self.current = self.tree = None
            return result

        def proposal_budget(requests):
            budget = self.budget
            if self.adaptive_tree:
                # Use the active batch that produces these proposals. A common
                # width keeps the next verifier step eligible for graph replay.
                budget = min(budget, 64 if requests == 1 else 16)
                if self.batch_node_budget and not self.ragged_budget and requests > 1:
                    budget = min(budget, max(2, self.batch_node_budget // requests))
            return budget

        def record_lattice(ids, edges, anchor, ancestor=None, raw_logits=False):
            start = event()
            budget = proposal_budget(ids.shape[0])
            ranking = "graph-soft" if self.score_policy.startswith(("graph-soft-", "graph-online", "graph-fit-", "graph-sem", "graph-cover-", "graph-fast-")) else self.score_policy
            if self.score_policy == "graph-fit-replace":
                ranking = "conditional"
            build_args = (
                self.mode,
                budget,
                self.branching,
                self.depth,
                self.score_policy == "spine",
                {"history": 0.25, "history-strong": 0.60}.get(self.score_policy, 0.0),
                {
                    "depth": 0.25,
                    "depth-light": 0.12,
                    "depth-strong": 0.50,
                    "depth-sparse": 0.25,
                    "depth-sparse16": 0.25,
                    "graph-depth": 0.25,
                    "graph-soft": 0.25,
                    "replay-main": 0.25,
                    "replay-fork": 0.25,
                    "lookup-root": 0.25,
                    "lookup-branch": 0.25,
                    "depth-sharp": 0.25,
                    "depth-soft": 0.25,
                }.get(ranking, 0.0) if self.score_policy not in ("graph-fast-risk", "graph-fast-flat") else 0.0,
            )
            inputs = (ids, edges, anchor) if ancestor is None else (ids, edges, anchor, ancestor)
            fit = self.score_policy if self.score_policy.startswith("graph-fit-") else None
            if fit and fit not in self.branch_tables:
                from dspine_branch_fit import load_table
                self.branch_tables[fit] = load_table(os.environ["TREE_BRANCH_TABLE"], fit, ids.device)
            semantic_policy = self.score_policy if self.score_policy.startswith("graph-sem") else None
            cover_depth = {"graph-cover-mid": 4, "graph-cover-deep": 8, "graph-cover-fork": 8}.get(self.score_policy, 0)
            cover_off = self.score_policy == "graph-cover-fork"
            key = (*build_args, tuple(ids.shape), ancestor is not None, fit, semantic_policy, cover_depth, cover_off, self.score_policy)

            def make_tree(buffers):
                lattice = buffers[:3]
                if self.score_policy in ("graph-fast-amplify", "graph-fast-pool", "graph-fast-risk"):
                    ids_, edges_, anchor_ = lattice
                    if self.score_policy == "graph-fast-risk":
                        # Learnable-free budget cost: confident rows can sustain deeper continuations.
                        risk = 0.5 * (1.0 - edges_[:, 3:].amax(-1, keepdim=True).exp())
                        adjusted = edges_[:, 3:] - risk
                    else:
                        beta = 0.5 if self.score_policy == "graph-fast-amplify" else -0.35
                        # The fallback row is the unary law. Only modify depths 4 and greater.
                        deep = edges_[:, 3:]
                        adjusted = (deep + beta * (deep - deep[:, :, 16:17])).log_softmax(-1)
                    lattice = (ids_, torch.cat((edges_[:, :3], adjusted), dim=1), anchor_)
                correction = buffers[3] if len(buffers) == 4 else None
                if semantic_policy:
                    correction = self.semantic.delta(buffers[0], shuffle=semantic_policy == "graph-sem-swap")
                return build(*lattice, *build_args, ancestor=correction, branch_table=self.branch_tables.get(fit),
                             cover_depth=cover_depth, cover_off=cover_off,
                             memory=self.suffix_memory if self.score_policy.startswith("graph-fast-mem") else None,
                             memory_mass=0.5 if self.score_policy.endswith("high") else 0.22,
                             keep_scores=self.ragged_budget and ids.shape[0] > 1, raw_logits=raw_logits)

            # Multi-request proposals may outlive this step if the scheduler
            # temporarily leaves a request unscheduled.
            batch_graph = (self.score_policy == "graph-dflash2" and ids.shape[0] > 1
                           and ids.shape[0] in proposal_graph_sizes)
            if (ids.shape[0] == 1 or batch_graph) and os.getenv("TREE_CUDA_GRAPH", "1") == "1":
                if key not in self.graphs:
                    buffers = tuple(t.clone() for t in inputs)
                    make_tree(buffers)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = make_tree(buffers)
                    self.graphs[key] = (buffers, graph, output)
                buffers, graph, nodes = self.graphs[key]
                for dst, src in zip(buffers, inputs):
                    dst.copy_(src)
                graph.replay()
                if batch_graph:
                    # The scheduler can defer individual requests beyond the
                    # next replay of this graph. Own the outstanding proposals.
                    nodes = Tree(nodes.tokens.clone(), nodes.parents.clone(), nodes.depths.clone())
            else:
                nodes = make_tree(inputs)
            if self.score_policy.startswith("lookup-") and ids.shape[0] == 1:
                from dspine_lookup import supplement

                supplement(nodes, *self.lookup_state, self.depth,
                           1 if self.score_policy == "lookup-root" else min(8, budget))
            self.tree = nodes
            if self.trace_first_miss or self.trace_branch_fit or self.semantic_mode:
                self.last_lattice = ids, edges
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
            if self.draft_fp8 and not self.draft_fp8_ready and self.mode != "off":
                from dflash_fp8 import install
                install(spec, self.draft_fp8)
                self.draft_fp8_ready = True
            if self.mode in ("off", "native"):
                if self.penultimate_repair is not None:
                    self.penultimate_repair.strength = 0.0
                return original_df(
                    spec,
                    num_reqs,
                    num_tokens_padded,
                    attn_metadata,
                    slot_mappings,
                    num_tokens_across_dp,
                    cudagraph_runtime_mode,
                )
            if (self.semantic_mode or self.score_policy.startswith("graph-sem")) and self.semantic is None:
                from dspine_semantic_probe import SemanticProbe, read_weights
                weights = None if self.semantic_mode in ("fit", "fit-pair") else read_weights()
                self.semantic = SemanticProbe(spec.model.model.transfer_codebook, weights)
            strength = {"repair": 0.35, "repair-strong": 0.80, "ancestor": 0.25}.get(
                self.score_policy, 0.0
            )
            if strength and self.penultimate_repair is None:
                from dspine_repair import PenultimateRepair

                self.penultimate_repair = PenultimateRepair(spec.model.model)
            if self.penultimate_repair is not None:
                self.penultimate_repair.strength = strength
                self.penultimate_repair.ancestor = self.score_policy == "ancestor"
                self.penultimate_repair.correction = None
            replay = self.score_policy in ("replay-main", "replay-fork")
            if replay and self.final_replay is None:
                from dspine_replay import FinalLayerReplay
                self.final_replay = FinalLayerReplay(spec.model.model)
            if self.final_replay is not None:
                self.final_replay.enabled = replay
            use_draft_graph = self.score_policy.startswith("graph-") and (
                self.score_policy != "graph-dflash2" or num_reqs in proposal_graph_sizes
            )
            score_depth = spec.num_speculative_steps
            if (os.getenv("TREE_LIMIT_SCORE_DEPTH") == "1"
                    and type(spec) is DFlash2Speculator and self.score_policy in ("graph-dflash2", "conditional")):
                score_depth = min(score_depth, self.depth, proposal_budget(num_reqs)-1)
            block_depth = None
            if (os.getenv("TREE_PACK_DRAFT_BLOCKS") == "1" and 17 <= num_reqs <= 24
                    and self.score_policy == "conditional" and spec.num_query_per_req >= 16):
                from rblock import candidates
                priority = spec._tree_block_priority[:num_reqs]
                if os.getenv("TREE_RBLOCK_GRAPH") == "1":
                    from dspine_graph import DraftGraph
                    if self.draft_graph is None:
                        self.draft_graph = DraftGraph()
                    ids, scores, block_depth = self.draft_graph.run(
                        spec, num_tokens_padded, attn_metadata, slot_mappings,
                        num_tokens_across_dp, cudagraph_runtime_mode, self.transition_top_k,
                        requests=num_reqs, dspine=False, packed_priority=priority)
                else:
                    ids, scores, block_depth = candidates(spec, priority, attn_metadata, slot_mappings)
                self.packed_draft_steps = getattr(self, "packed_draft_steps", 0) + 1
            elif use_draft_graph:
                if self.draft_graph is None:
                    from dspine_graph import DraftGraph
                    self.draft_graph = DraftGraph()
                ids, scores = self.draft_graph.run(
                    spec, num_tokens_padded, attn_metadata, slot_mappings,
                    num_tokens_across_dp, cudagraph_runtime_mode, self.transition_top_k,
                    dspine=self.score_policy != "graph-dflash2",
                    requests=num_reqs,
                    score_depth=score_depth,
                    fast_mode=self.score_policy if self.score_policy.startswith("graph-fast-") else None,
                )
            else:
                last = spec._run_model(
                    num_tokens_padded,
                    attn_metadata,
                    slot_mappings,
                    num_tokens_across_dp,
                    cudagraph_runtime_mode,
                )
                if isinstance(last, tuple):
                    ids, scores = spec._prepare_candidates(
                        last,
                        num_reqs,
                        candidate_limit=self.transition_top_k,
                        repair=self.penultimate_repair if strength else None,
                        parent_limit={"depth-sparse": 8, "depth-sparse16": 16, "depth-sharp": 16, "depth-soft": 16, "lookup-root": 16, "lookup-branch": 16, "replay-main": 16, "replay-fork": 16}.get(
                            self.score_policy
                        ),
                    )
                elif score_depth < spec.num_speculative_steps:
                    from dspine_graph import dflash_candidates
                    ids, scores = dflash_candidates(spec, last, num_reqs, score_depth)
                else:
                    slots = spec.num_speculative_steps
                    hidden = last[spec.sample_indices[: num_reqs * slots]]
                    ids, unary = spec.model.compute_candidates(hidden)
                    ids = ids.view(num_reqs, slots, spec.top_k)
                    hidden = hidden.view(num_reqs, slots, -1)
                    scores = spec._score_candidates(ids, unary.view_as(ids), hidden)
            if replay:
                updated, pilot, split = self.final_replay.run(
                    spec, ids, scores, attn_metadata, slot_mappings, num_tokens_across_dp,
                    cudagraph_runtime_mode, self.score_policy == "replay-fork",
                )
                if self.score_policy == "replay-main":
                    ids, scores = updated
            if os.getenv("TREE_PACK_DRAFT_BLOCKS") == "1":
                spec._tree_block_history.finish(scores)
            query_width = spec.num_query_per_req
            anchor = spec.input_buffers.input_ids[
                : num_reqs * query_width : query_width
            ]
            scale = {"depth-sharp": 1.5, "depth-soft": 0.7, "graph-soft": 0.7}.get(self.score_policy, 1.0)
            if self.score_policy.startswith(("graph-soft-", "graph-online", "graph-fit-", "graph-sem", "graph-cover-", "graph-fast-")):
                scale = 0.7
            raw_logits = (os.getenv("TREE_FUSED_RANK") == "1"
                          and self.score_policy in ("conditional", "graph-dflash2")
                          and not (self.trace_first_miss or self.trace_branch_fit or self.semantic_mode))
            if block_depth is not None:
                raw_logits = False
            if raw_logits:
                edges = scores
            else:
                logits = scores.float()
                edges = (logits if scale == 1.0 else logits * scale).log_softmax(-1)
                if block_depth is not None:
                    level = torch.arange(ids.size(1), device=ids.device)
                    edges.masked_fill_(level[None, :, None, None] >= block_depth[:, None, None, None],
                                       -torch.inf)
            if self.score_policy.startswith("graph-online"):
                prior = int(self.score_policy.removeprefix("graph-online"))
                edges = self.request_calibration.score(ids, edges, prior)
            if self.score_policy == "shrink":
                # Use the upstream greedy walk to identify cells closer to the
                # draft's latent history. Back off other parent rows toward
                # that history's predictive distribution in probability space.
                spec.candidate_sampler.sample(
                    ids, scores, num_reqs, spec.sample_pos, spec.sample_idx_mapping,
                    spec.temperature, spec.seeds, spec.draft_tokens, None,
                    spec.use_fp64_gumbel,
                )
                walk = spec.draft_tokens[:num_reqs]
                native_parent = ids[:, :-1] == walk[:, :-1, None]
                shape = (num_reqs, ids.size(1) - 1, 1, ids.size(-1))
                reference = spec.candidate_sampler.scores[:num_reqs, 1:].float()
                reference = reference.log_softmax(-1).view(shape)
                side = edges[:, 1:]
                # Pool each off-path row with the native conditional row.
                pooled = torch.logaddexp(side, reference) - math.log(2)
                edges = torch.cat(
                    (edges[:, :1], torch.where(native_parent[..., None], side, pooled)),
                    dim=1,
                )
            correction = self.penultimate_repair.correction if strength else None
            record_lattice(ids, edges, anchor, ancestor=correction, raw_logits=raw_logits)
            if self.score_policy == "replay-fork":
                self.final_replay.graft(self.tree, updated, pilot, split)

        def propose(spec, input_batch, *args, **kwargs):
            batch = input_batch

            def pad(tensor):
                return torch.nn.functional.pad(
                    tensor, (0, self.capacity - tensor.size(1)), value=0
                )

            if self.mode in ("off", "native") or kwargs.get("dummy_run"):
                measure = self.mode == "native" and not kwargs.get("dummy_run")
                start = event() if measure else None
                native = original_propose(spec, batch, *args, **kwargs)
                self.width = native.size(1)
                if measure and self.width > 0:
                    self.events["draft"].append((start, event()))
                    self.current = {
                        "nodes": self.width + 1,
                        "steps": 0,
                        "verified_inputs": 0,
                        "committed": 0,
                    }
                return pad(native)
            self.current = self.tree = None
            start = event()
            path = self.verifier.path
            layout = self.verifier.uniform_path
            if path is not None and layout is None:
                layout = path.reshape(1, -1), batch.num_tokens
            if (fuse_features and layout is not None and args[3]
                    and not self.verifier.paths_to_pack and layout[0].stride(-1) == 1
                    and all(t.stride(-1) == 1 and t.size(1) == args[3][0].size(1) for t in args[3])):
                spec._tree_feature_layout = layout
                path = self.verifier.path = self.verifier.uniform_path = None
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
            if os.getenv("TREE_PACK_DRAFT_BLOCKS") == "1":
                from rblock import History
                if not hasattr(spec, "_tree_block_history"):
                    spec._tree_block_history = History(spec)
                spec._tree_block_priority = spec._tree_block_history.begin(batch, args[5])
            try:
                draft = original_propose(spec, batch, *args, **kwargs)
            finally:
                if fuse_features:
                    spec._tree_feature_layout = None
            end = event()
            if kwargs.get("num_speculative_tokens") == 0:
                self.width = 0
                self.events["draft"].append((start, end))
                return pad(draft)
            if self.prompt_chains:
                self.prompt_chains.proposals(batch, self.tree)
            draft = self.tree.tokens[:, 1:]
            self.width = draft.size(1)
            self.proposal_widths[self.width + 1] = (
                self.proposal_widths.get(self.width + 1, 0) + 1
            )
            if self.tree is not None:
                self.proposal_batch = ((tuple(batch.req_ids), self.tree)
                                       if os.getenv("TREE_BATCH_VIEWS") == "1" and batch.num_reqs > 1 else None)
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
            if (self.ragged_budget and self.tree is not None and self.tree.scores is not None
                    and batch.num_reqs * (1 + drafts.size(1)) > self.batch_node_budget
                    and not batch.has_structured_output_reqs):
                # The host scheduler already owns the per-request draft widths.
                # Reserve the root and one child per request, then give every
                # remaining slot to the highest-scoring reachable prefix.
                scores = self.tree.scores[:, 2:]
                extra = self.batch_node_budget - 2 * batch.num_reqs
                selected = scores.flatten().argsort(descending=True, stable=True)[:extra]
                targets = selected // scores.size(1)
                counts = torch.zeros(batch.num_reqs, device=scores.device, dtype=torch.int32)
                counts.scatter_add_(0, targets, torch.ones_like(targets, dtype=torch.int32))
                for req, width in zip(batch.req_ids, counts.tolist(), strict=True):
                    handler._draft_tokens_by_req[req] = 1 + width
                return
            result = original_set(handler, batch, drafts)
            if self.prompt_chains and drafts.size(1):
                handler._draft_tokens_by_req.update(self.prompt_chains.widths)
            return result

        def discard(handler, req):
            self.pending.pop(req, None)
            return original_discard(handler, req)

        GPUModelRunner.execute_model = execute
        GPUModelRunner.prepare_attn = prepare
        DFlashSpeculator.__init__ = init
        GPUModelRunner.sample = sample
        DFlash2Speculator._generate_draft = df
        DFlashSpeculator.propose = propose
        if fuse_features:
            DFlashSpeculator._store_hidden_states = store_features
        DraftTokensHandler.set_draft_tokens = publish
        DraftTokensHandler.discard = discard
        self.verifier.install()
