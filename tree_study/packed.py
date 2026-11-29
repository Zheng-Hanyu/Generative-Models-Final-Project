"""Packed vLLM verifier for the pinned Qwen hybrid target.

The scheduler allocates ordinary speculative slots. Attention sees the prefix
and node ancestors. Tree-WY leaves the GDN cache read-only during verification. The accepted KV
rows, GDN state, convolution window and hidden rows are committed to the slots
expected by the stock vLLM continuation.
"""

from dataclasses import replace

import gdn_wy
import torch
import triton
import triton.language as tl
from mask import layout


@triton.jit
def _stage_gdn(
    x,
    residual,
    out,
    out_residual,
    slots,
    previous,
    out_slots,
    out_previous,
    ROWS: tl.constexpr,
    DIM: tl.constexpr,
    SLOT_ROWS: tl.constexpr,
    SLOT_WIDTH: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    LAYER_SLOTS=(),
    LAYER_PREVIOUS=(),
    LAYER_STRIDES: tl.constexpr = (),
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + i, i < ROWS * DIM, other=0)
    tl.store(out + i, values, i < ROWS * DIM)
    if residual is not None:
        values = tl.load(residual + i, i < ROWS * DIM, other=0)
        tl.store(out_residual + i, values, i < ROWS * DIM)
    if len(LAYER_STRIDES) > 0:
        if tl.program_id(0) * BLOCK < SLOT_ROWS * SLOT_WIDTH:
            for layer in tl.static_range(len(LAYER_STRIDES)):
                row = i // SLOT_WIDTH
                col = i % SLOT_WIDTH
                slot = tl.load(
                    LAYER_SLOTS[layer] + row * LAYER_STRIDES[layer] + col,
                    row < SLOT_ROWS,
                    other=0,
                )
                tl.store(
                    out_slots + layer * SLOT_ROWS * SLOT_WIDTH + i,
                    slot,
                    row < SLOT_ROWS,
                )
                accepted = tl.load(LAYER_PREVIOUS[layer] + i, i < SLOT_ROWS, other=0)
                tl.store(out_previous + layer * SLOT_ROWS + i, accepted, i < SLOT_ROWS)
    else:
        if tl.program_id(0) * BLOCK < SLOT_ROWS * SLOT_WIDTH:
            count = SLOT_ROWS * SLOT_WIDTH
            src = (i // SLOT_WIDTH) * SLOT_STRIDE + i % SLOT_WIDTH
            indices = tl.load(slots + src, i < count, other=0)
            tl.store(out_slots + i, indices, i < count)
            accepted = tl.load(previous + i, i < SLOT_ROWS, other=0)
            tl.store(out_previous + i, accepted, i < SLOT_ROWS)


@triton.jit
def _virtual_indices(
    paths,
    depths,
    indices,
    table,
    lengths,
    prefix,
    PAGE: tl.constexpr,
    TAIL: tl.constexpr,
    PATH: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    TABLE_WIDTH: tl.constexpr = 0,
    PAGE_OFFSET=0,
    REQUEST_OFFSET=0,
):
    shared = prefix // PAGE
    pages = shared + TAIL
    table_width = TABLE_WIDTH if TABLE_WIDTH else pages
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tail_row = i - shared * PAGE
    node = tail_row // (TAIL * PAGE)
    relative = tail_row % (TAIL * PAGE) - prefix % PAGE
    dep = tl.load(depths + node, (node >= 0) & (node < N), other=0)
    ancestor = tl.load(
        paths + node * PATH + tl.minimum(relative, dep),
        (node >= 0) & (node < N) & (relative >= 0),
        other=0,
    )
    token = tl.where(relative >= 0, prefix + ancestor, prefix + relative)
    tl.store(
        indices + i,
        REQUEST_OFFSET + tl.where(tail_row < 0, i, token),
        i < (shared + N * TAIL) * PAGE,
    )
    col = i % table_width
    slot = tl.where(col < shared, col, (i // table_width) * TAIL + col)
    tl.store(
        table + i, PAGE_OFFSET + tl.where(col < pages, slot, 0), i < N * table_width
    )
    dep = tl.load(depths + i, i < N, other=0)
    tl.store(lengths + i, prefix + dep + 1, i < N)


@triton.jit
def _gather_kv(
    cache,
    table,
    indices,
    out,
    PAGE: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    SB: tl.constexpr,
    SP: tl.constexpr,
    SH: tl.constexpr,
    BLOCK: tl.constexpr,
    row_count=None,
    ROWS: tl.constexpr = 1,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    offset = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = row < row_count if row_count is not None else row >= 0
    token = tl.load(indices + row, valid, other=0)
    page = tl.load(table + token // PAGE, valid, other=0).to(tl.int64)
    src = (
        (page * SB + (token % PAGE) * SP)[:, None]
        + (offset // WIDTH) * SH
        + offset % WIDTH
    )
    mask = valid[:, None] & (offset[None, :] < HEADS * WIDTH)
    value = tl.load(cache + src, mask, other=0)
    tl.store(out + row[:, None] * HEADS * WIDTH + offset[None, :], value, mask)


class PackedVerifier:
    def __init__(self):
        self.split_bf16 = True
        self.max_depth = 16
        self.fused_kv = False
        self.mlp_graph = False
        self.mlp_graphs = {}
        self.gdn_graph = False
        self.gdn_graphs = {}
        self.decoder_graph = True
        self.graph_shrink = False
        self.merge_decoder_graphs = False
        self.decoder_graphs = {}
        self.layouts = {}
        self.gdn_scratch = {}
        self.graph_slots = None
        self.active = False
        self.tree = None
        self.path = None
        self.layers = []
        self.requests = []
        self.children = []
        self.batch_buffers = {}
        self.uniform = None
        self.paths_to_pack = []
        self.uniform_path = None
        self.target_batch = None
        self.projection_splits = {}
        self.norm_segments = None

    def begin_batch(self, batch, trees):
        if len(trees) == 1:
            self.begin(batch, trees[0])
            return
        self.requests = []
        self.attention_index = None
        self.uniform = None
        width = trees[0].tokens.shape[1]
        batch_size = len(trees)
        if width <= 32 and all(n == width for n in batch.num_scheduled_tokens):
            self.uniform = self.uniform_buffers(batch_size, width, trees[0].depths)
        batch_layout = (
            self.graph_shrink and self.uniform is not None and batch_size >= 4
        )
        while len(self.children) < batch_size:
            self.children.append(PackedVerifier())
        for row, tree in enumerate(trees):
            child = self.children[row]
            start, stop = map(int, batch.query_start_loc_np[row : row + 2])
            child.max_depth = self.max_depth
            child.fused_kv = self.fused_kv
            plan = None
            if self.uniform is not None:
                depth, bits, window, paths = self.uniform[:4]
                plan = (
                    depth[row],
                    bits[row],
                    window[row],
                    paths[row],
                )
            child.begin_request(
                stop - start,
                int(batch.num_computed_tokens_np[row]),
                tree,
                plan,
                defer_layout=batch_layout,
            )
            self.requests.append((slice(start, stop), child))
        if batch_layout:
            depth, bits, window, paths = self.uniform[:4]
            parents = torch.cat([tree.parents[:, :width] for tree in trees])
            depths = torch.cat([tree.depths[:, :width] for tree in trees])
            layout[(batch_size,)](
                parents,
                depths,
                depth,
                bits,
                window,
                paths,
                width,
                triton.next_power_of_2(width),
                1,
                paths.shape[-1],
                LEAF_OUTPUTS=True,
                BATCHED=True,
            )
        self.active = True

    def uniform_buffers(self, requests, n, depth):
        max_path = min(self.max_depth + 1, n)
        key = requests, n, max_path
        buffers = self.batch_buffers.get(key)
        if buffers is None:
            shape = requests, n
            buffers = (
                depth.new_empty(shape),
                depth.new_empty((*shape, 1), dtype=torch.int32),
                depth.new_empty((*shape, 4), dtype=torch.int64),
                depth.new_empty((*shape, max_path), dtype=torch.int32),
                depth.new_empty((*shape, 2 * 16 * 128), dtype=torch.float32),
                depth.new_empty((*shape, 2, 48), dtype=torch.float32),
            )
            self.batch_buffers[key] = buffers
        return buffers

    def begin(self, batch, tree):
        # The scheduler may shorten the final lookahead. A best-first/BFS
        # prefix remains prefix-closed.
        n = batch.num_tokens
        if n != batch.num_draft_tokens + 1 or n > tree.tokens.shape[1]:
            raise ValueError("Expected a single speculative decode batch")
        self.requests = []
        self.uniform = None
        self.begin_request(n, int(batch.num_computed_tokens_np[0]), tree)

    def begin_request(self, n, prefix, tree, batch_plan=None, *, defer_layout=False):
        if not 1 <= n <= 32:
            raise ValueError("Live verification is limited to 32 scheduled tree rows")
        self.tree = tree
        self.n = n
        self.prefix = prefix
        self.parent = tree.parents[0, :n].contiguous()
        depth = tree.depths[0, :n]
        self.max_path = min(self.max_depth + 1, n)
        self.layout_key = n, self.max_path
        plan = (
            batch_plan if batch_plan is not None else self.layouts.get(self.layout_key)
        )
        if plan is None:
            plan = (
                torch.empty_like(depth),
                depth.new_empty((n, 1), dtype=torch.int32),
                depth.new_empty((n, 4), dtype=torch.int64),
                depth.new_empty((n, self.max_path), dtype=torch.int32),
            )
            self.layouts[self.layout_key] = plan
        self.depth, self.bits, self.window, self.paths = plan
        if not defer_layout:
            layout[(1,)](
                self.parent,
                depth,
                self.depth,
                self.bits,
                self.window,
                self.paths,
                n,
                triton.next_power_of_2(n),
                1,
                self.max_path,
                LEAF_OUTPUTS=True,
            )
        if batch_plan is None:
            scratch = self.gdn_scratch.get(self.layout_key)
            if scratch is None:
                gates = depth.new_empty((n, 2, 48), dtype=torch.float32)
                scratch = gates.new_empty((n, 2 * 16 * 128)), gates
                self.gdn_scratch[self.layout_key] = scratch
            self.refine_qk, self.gates = scratch
        self.layers = []
        self.active = True
        self.attention_index = None

    def state_slots(self, layer, requests=0):
        from vllm.forward_context import get_forward_context

        meta = get_forward_context().attn_metadata[layer.prefix]
        if requests:
            return meta.spec_state_indices_tensor[:requests], meta.num_accepted_tokens[
                :requests
            ]
        return meta.spec_state_indices_tensor[0], meta.num_accepted_tokens

    def gdn(
        self,
        layer,
        mixed_qkv,
        b,
        a,
        core_attn_out,
        state_slots=None,
        batch_buffers=None,
        requests=(),
    ):
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        slots, previous = state_slots or self.graph_slots or self.state_slots(layer)
        conv, state = layer.kv_cache
        if not is_conv_state_dim_first():
            conv = conv.transpose(-1, -2)
        w = layer.conv1d.weight.squeeze(1)
        assert w.shape[1] == 4 and layer.conv1d.bias is None and state.stride(-1) == 1
        n, d = self.n, mixed_qkv.shape[-1]
        if batch_buffers is None:
            depth, bits, window, paths = self.depth, self.bits, self.window, self.paths
            qk, gates = self.refine_qk, self.gates
            batch_size, stride, batch_width = 1, 0, 0
        else:
            depth, bits, window, paths, qk, gates = batch_buffers
            batch_size, stride, batch_width = len(requests), slots.stride(0), n
        x = torch.empty((batch_size * n, d), device=a.device, dtype=mixed_qkv.dtype)
        hv = layer.num_v_heads
        h = layer.num_k_heads
        k, v = layer.head_k_dim, layer.head_v_dim
        assert (h, hv, k, v) == (16, 48, 128, 128)
        assert (
            state.stride(-2) == k and state.stride(-3) == v * k and layer.tp_size == 1
        )
        gdn_wy.prepare_small_tree[(n, d // 512, batch_size)](
            mixed_qkv,
            w,
            conv,
            slots,
            previous,
            window,
            x,
            qk,
            a,
            b,
            layer.A_log,
            layer.dt_bias,
            gates,
            a.stride(0),
            b.stride(0),
            d,
            mixed_qkv.stride(0),
            w.stride(0),
            *conv.stride(),
            batch_width,
            stride,
        )
        cols = 16
        gdn_wy.verify_leaves[(n, hv * v // cols, batch_size)](
            x,
            qk,
            gates,
            paths,
            depth,
            bits,
            slots,
            previous,
            state,
            core_attn_out,
            self.max_path,
            h,
            hv,
            k,
            v,
            d,
            state.stride(0),
            cols,
            n,
            stride,
            enable_fp_fusion=False,
        )
        shape = (h, hv, k, v, d, a.stride(0), b.stride(0), state.stride(0))
        if requests:
            for row, (tokens, child) in enumerate(requests):
                child.gdn_shape = shape
                child.layers.append(
                    (
                        "gdn",
                        state,
                        slots[row],
                        conv,
                        mixed_qkv[tokens],
                        previous[row : row + 1],
                        x[tokens],
                        a[tokens],
                        b[tokens],
                        layer.A_log,
                        layer.dt_bias,
                    )
                )
        else:
            self.gdn_shape = shape
            self.layers.append(
                (
                    "gdn",
                    state,
                    slots,
                    conv,
                    mixed_qkv,
                    previous,
                    x,
                    a,
                    b,
                    layer.A_log,
                    layer.dt_bias,
                )
            )

    def accept(self, runner, hidden, batch):
        from vllm.v1.worker.gpu.sample.output import SamplerOutput

        pred = runner.model_state.compute_sample_logits(
            hidden[batch.logits_indices]
        ).argmax(-1)
        if self.uniform is not None:
            from commit import select_and_commit_batch
            from trees import Tree

            children = [child for _, child in self.requests]
            first = children[0]
            tree = Tree(
                torch.cat([child.tree.tokens for child in children]),
                torch.cat([child.tree.parents for child in children]),
                self.uniform[0],
            )
            path, out, count, rejected = select_and_commit_batch(
                tree,
                first.n,
                pred,
                self.uniform[2],
                [child.layers for child in children],
                first.gdn_shape,
                first.max_path,
            )
            self.uniform_path = path, first.n
            for child in children:
                child.layers.clear()
                child.active = False
            self.uniform = None
            self.requests = []
            self.active = False
        elif self.requests:
            width = max(child.n for _, child in self.requests)
            out = pred.new_full((len(self.requests), width), -1)
            counts = []
            rejections = []
            self.paths_to_pack = []
            for row, (tokens, child) in enumerate(self.requests):
                start, end = map(int, batch.cu_num_logits_np[row : row + 2])
                assert end - start == child.n
                local_path, emitted, count, rejected = child.commit(pred[start:end])
                out[row, : child.n].copy_(emitted[0])
                counts.append(count)
                rejections.append(rejected)
                self.paths_to_pack.append((tokens.start, local_path))
            count, rejected = torch.cat(counts), torch.cat(rejections)
            self.requests = []
            self.active = False
        else:
            self.path, out, count, rejected = self.commit(pred)
        return SamplerOutput(out, None, None, count, rejected), count, rejected

    def commit(self, pred):
        from commit import select_and_commit

        result = select_and_commit(
            self.tree,
            self.n,
            pred,
            self.window,
            self.layers,
            gdn_shape=self.gdn_shape,
            max_path=self.max_path,
        )
        self.layers.clear()
        self.active = False
        return result

    def install(self):
        from vllm.model_executor.models.qwen3_5 import Qwen3NextMLP
        from vllm.models.qwen3_5.nvidia import model as qwen
        from vllm.models.qwen3_5.nvidia.ops.fused_gdn_gated_norm import (
            _fused_gdn_gated_rms_norm_kernel,
        )
        from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
            calc_rows_per_block,
        )

        Qwen3_5DecoderLayer = qwen.Qwen3_5DecoderLayer
        original_norm = qwen.fused_gdn_gated_rms_norm

        def gated_norm(
            x,
            z,
            weight,
            out,
            eps,
            num_v_heads,
            head_v_dim,
            norm_before_gate,
            activation,
            scale=None,
        ):
            batch = self.target_batch
            use_segments = (
                batch is not None
                and batch.num_reqs > 1
                and x.shape[0] == batch.num_tokens
            )
            segments = self.norm_segments if use_segments else ()
            if segments is None:
                # The stock kernel changes its floating-point reduction with
                # rows per block. Select it from each request's own width.
                segments = []
                start = 0
                for width in batch.num_scheduled_tokens:
                    end = start + int(width)
                    rows = calc_rows_per_block(int(width), x.device)
                    if segments and segments[-1][2] == rows:
                        segments[-1] = (segments[-1][0], end, rows)
                    else:
                        segments.append((start, end, rows))
                    start = end
                if len(segments) == 1 and segments[0][2] == calc_rows_per_block(
                    x.shape[0], x.device
                ):
                    segments = []
                self.norm_segments = segments
            if not segments:
                return original_norm(
                    x,
                    z,
                    weight,
                    out,
                    eps,
                    num_v_heads,
                    head_v_dim,
                    norm_before_gate,
                    activation,
                    scale,
                )
            block = triton.next_power_of_2(head_v_dim)
            for start, end, rows in segments:
                region = slice(start, end)
                _fused_gdn_gated_rms_norm_kernel[
                    (triton.cdiv(end - start, rows), num_v_heads)
                ](
                    x[region],
                    z[region],
                    weight,
                    out[region],
                    weight if scale is None else scale,
                    x.stride(0),
                    z.stride(0),
                    out.stride(0),
                    end - start,
                    eps,
                    N=head_v_dim,
                    BLOCK_N=block,
                    ROWS_PER_BLOCK=rows,
                    NORM_BEFORE_GATE=norm_before_gate,
                    ACTIVATION=activation,
                    QUANT_FP8=scale is not None,
                    num_warps=min(max(block // 256, 1), 8),
                )

        qwen.fused_gdn_gated_rms_norm = gated_norm
        original_mlp = Qwen3NextMLP.forward

        def mlp(layer, x):
            if (
                not self.active
                or self.requests
                or not self.mlp_graph
                or self.graph_slots is not None
                or x.shape[0] != self.tree.tokens.shape[1]
            ):
                return original_mlp(layer, x)
            key = (layer, x.shape[0])
            if key not in self.mlp_graphs:
                static = x.clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = original_mlp(layer, static)
                self.mlp_graphs[key] = (graph, static, output)
            graph, static, output = self.mlp_graphs[key]
            static.copy_(x)
            graph.replay()
            return output

        Qwen3NextMLP.forward = mlp
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            UnquantizedEmbeddingMethod,
        )

        def align_rows(original):
            def one_request(method, layer, x, *args, **kwargs):
                if (
                    self.active
                    and isinstance(x, torch.Tensor)
                    and x.ndim == 2
                    and x.shape[0] in (9, 17, 24)
                ):
                    rows = x.shape[0]
                    padded = torch.nn.functional.pad(
                        x, (0, 0, 0, triton.next_power_of_2(rows) - rows)
                    )
                    return original(method, layer, padded, *args, **kwargs)[:rows]
                if (
                    self.active
                    and self.split_bf16
                    and not isinstance(method, Fp8LinearMethod)
                    and isinstance(x, torch.Tensor)
                    and x.ndim == 2
                    and x.shape[0] > 64
                ):
                    # The packed BF16 projections change rounding for wide M.
                    # Keep each call in the range checked against greedy AR.
                    return torch.cat(
                        [
                            original(method, layer, chunk, *args, **kwargs)
                            for chunk in x.split(64)
                        ]
                    )
                return original(method, layer, x, *args, **kwargs)

            def apply(method, layer, x, *args, **kwargs):
                batch = self.target_batch
                if (
                    self.split_bf16
                    and batch is not None
                    and batch.num_reqs > 1
                    and isinstance(x, torch.Tensor)
                    and x.ndim == 2
                    and x.dtype == torch.bfloat16
                    and not isinstance(method, Fp8LinearMethod)
                ):
                    # Keep the BF16 GEMM row regime local to each request.
                    widths = self.projection_splits.get(x.shape[0])
                    if widths:
                        return torch.cat(
                            [
                                one_request(method, layer, part, *args, **kwargs)
                                for part in x.split(widths)
                            ]
                        )
                if batch is not None and batch.num_reqs > 1:
                    # The one-request padding rules refer to tree sizes,
                    # not to the sum of the independent requests' nodes.
                    return original(method, layer, x, *args, **kwargs)
                return one_request(method, layer, x, *args, **kwargs)

            return apply

        for cls in (
            UnquantizedLinearMethod,
            UnquantizedEmbeddingMethod,
            Fp8LinearMethod,
        ):
            cls.apply = align_rows(cls.apply)
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention as GDN,
        )
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        from vllm.v1.worker.gpu.model_states.default import DefaultModelState

        original_inputs = DefaultModelState.prepare_inputs
        original_attn = FlashAttentionImpl.forward
        original_gdn = GDN._forward_core
        original_fused = GDN._can_use_fused_gdn_mtp_decode

        original_gdn_forward = GDN.forward_cuda
        original_decoder = Qwen3_5DecoderLayer.forward
        original_model = qwen.Qwen3_5Model.forward

        def can_capture():
            return (
                self.active
                and not self.requests
                and self.gdn_graph
                and self.graph_slots is None
                and self.n == self.tree.tokens.shape[1]
            )

        def capture_gdn(
            graphs,
            module,
            attention,
            x,
            residual,
            forward,
            batched=False,
            layer_count=1,
            layer_inputs=None,
        ):
            verifiers = [child for _, child in self.requests] if batched else [self]
            if layer_inputs is None:
                slots, previous = self.state_slots(
                    attention, len(verifiers) if batched else 0
                )
            else:
                slots, previous = layer_inputs[0]
            key = module, verifiers[0].layout_key, slots.shape, residual is None
            entry = graphs.get(key)
            if entry is None:
                static = x.clone()
                static_residual = None if residual is None else residual.clone()
                if layer_inputs is None:
                    static_slots = slots.clone(memory_format=torch.contiguous_format)
                    static_previous = previous.clone()
                else:
                    static_slots = torch.cat(
                        [slot.reshape(len(verifiers), -1) for slot, _ in layer_inputs]
                    )
                    static_previous = torch.cat(
                        [prev[: len(verifiers)] for _, prev in layer_inputs]
                    )
                graph = torch.cuda.CUDAGraph()
                # Both capture paths only read the recurrent cache. Keep all
                # graph inputs and the captured commit record alive together.
                self.graph_slots = static_slots, static_previous
                try:
                    forward(static, static_residual)
                    for verifier in verifiers:
                        del verifier.layers[-layer_count:]
                    self.graph_slots = static_slots, static_previous
                    with torch.cuda.graph(graph):
                        output = forward(static, static_residual)
                    records = [verifier.layers[-layer_count:] for verifier in verifiers]
                    for verifier in verifiers:
                        del verifier.layers[-layer_count:]
                finally:
                    self.graph_slots = None
                entry = (
                    graph,
                    static,
                    static_residual,
                    static_slots,
                    static_previous,
                    output,
                    records,
                )
                graphs[key] = entry
            (
                graph,
                static,
                static_residual,
                static_slots,
                static_previous,
                output,
                records,
            ) = entry
            assert x.is_contiguous()
            assert residual is None or residual.is_contiguous()
            layer_slots, layer_previous = (
                zip(*layer_inputs) if layer_inputs else ((), ())
            )
            _stage_gdn[(triton.cdiv(x.numel(), 256),)](
                x,
                residual,
                static,
                static_residual,
                slots,
                previous,
                static_slots,
                static_previous,
                x.shape[0],
                x.shape[1],
                len(verifiers),
                slots.size(-1),
                slots.stride(0),
                256,
                layer_slots,
                layer_previous,
                tuple(slot.stride(0) for slot in layer_slots),
            )
            graph.replay()
            for verifier, record in zip(verifiers, records, strict=True):
                verifier.layers.extend(record)
            return output

        def gdn_forward(layer, hidden_states, qkvz_input=None):
            if not can_capture() or qkvz_input is not None:
                return original_gdn_forward(layer, hidden_states, qkvz_input)
            return capture_gdn(
                self.gdn_graphs,
                layer,
                layer,
                hidden_states,
                None,
                lambda x, _: original_gdn_forward(layer, x),
            )

        def capture_shape():
            # Capture full-width batches as requests finish and concurrency
            # shrinks. Mixed-width batches keep the request-local eager path.
            batch_capture = (
                self.active
                and self.gdn_graph
                and self.graph_slots is None
                and self.uniform is not None
                and (
                    2 <= len(self.requests) <= (16 if self.graph_shrink else 8)
                    or len(self.requests) == 16
                )
                and self.requests[0][1].n <= 32
            )
            single_capture = can_capture() and self.n <= 32
            return batch_capture, single_capture

        def decoder(layer, hidden_states, residual, positions, **kwargs):
            def forward(x, residual):
                return original_decoder(layer, x, residual, positions, **kwargs)

            batch_capture, single_capture = capture_shape()
            if (
                not (batch_capture or single_capture)
                or not self.decoder_graph
                or not self.mlp_graph
                or layer.layer_type != "linear_attention"
            ):
                return forward(hidden_states, residual)
            # Linear attention does not consume position IDs. Fuse the norms,
            # GDN and MLP into one replay with a single input-staging kernel.
            return capture_gdn(
                self.decoder_graphs,
                layer,
                layer.linear_attn,
                hidden_states,
                residual,
                forward,
                batched=batch_capture,
            )

        def model_forward(
            model, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
        ):
            batch_capture, single_capture = capture_shape()
            pp = qwen.get_pp_group()
            if (
                not self.merge_decoder_graphs
                or not self.decoder_graph
                or not self.mlp_graph
                or not (batch_capture or single_capture)
                or not (pp.is_first_rank and pp.is_last_rank)
                or model.use_sequence_parallel
                or model.mlp_output_is_partial
            ):
                return original_model(
                    model, input_ids, positions, intermediate_tensors, inputs_embeds
                )

            hidden = (
                model.embed_input_ids(input_ids)
                if inputs_embeds is None
                else inputs_embeds
            )
            residual = None
            aux = model._maybe_add_hidden_state([], 0, hidden, residual)
            index = model.start_layer
            while index < model.end_layer:
                layer = model.layers[index]
                stop = index + 1
                if layer.layer_type == "linear_attention":
                    while (
                        stop < model.end_layer
                        and model.layers[stop].layer_type == "linear_attention"
                    ):
                        stop += 1
                if stop - index > 1:
                    layers = tuple(model.layers[i] for i in range(index, stop))
                    requests = len(self.requests) if batch_capture else 0
                    state_inputs = [
                        self.state_slots(item.linear_attn, requests) for item in layers
                    ]

                    request_count = requests if batch_capture else 1

                    def forward(
                        x,
                        r,
                        layers=layers,
                        start=index + 1,
                        request_count=request_count,
                    ):
                        features = []
                        all_slots, all_previous = self.graph_slots
                        for offset, item in enumerate(layers):
                            first = offset * request_count
                            last = first + request_count
                            slots = all_slots[first:last]
                            self.graph_slots = (
                                slots if batch_capture else slots[0],
                                all_previous[first:last],
                            )
                            x, r = original_decoder(item, x, r, positions)
                            model._maybe_add_hidden_state(
                                features, start + offset, x, r
                            )
                        return x, r, features

                    hidden, residual, features = capture_gdn(
                        self.decoder_graphs,
                        layers,
                        layer.linear_attn,
                        hidden,
                        residual,
                        forward,
                        batch_capture,
                        len(layers),
                        state_inputs,
                    )
                    aux.extend(features)
                    index = stop
                    continue
                hidden, residual = layer(
                    positions=positions, hidden_states=hidden, residual=residual
                )
                index += 1
                model._maybe_add_hidden_state(aux, index, hidden, residual)

            hidden, _ = model.norm(hidden, residual)
            return (hidden, aux) if aux else hidden

        def inputs(model, batch, states):
            data = original_inputs(model, batch, states)
            if self.active:
                pos = data.get("positions", batch.positions)
                # This experiment uses text-only prompts. Preserve multimodal
                # RoPE axis offsets already supplied by the engine.
                if self.requests:
                    data["positions"] = torch.cat(
                        [
                            pos[..., tokens.start : tokens.start + 1] + child.depth
                            for tokens, child in self.requests
                        ],
                        dim=-1,
                    )
                else:
                    data["positions"] = pos[..., :1] + self.depth
            return data

        def tree_attention(
            verifier,
            impl,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            *args,
            **kw,
        ):
            # Present a compact chronological KV sequence for every query
            # to the engine's stock FA4 kernel in one launch.
            pages = kv_cache.transpose(1, 2)
            if verifier.attention_index is None:
                n = verifier.n
                device = query.device
                prefix = verifier.prefix
                page = pages.shape[1]
                shared, remainder = divmod(prefix, page)
                tail = triton.cdiv(remainder + verifier.max_path, page)
                num_pages = shared + tail
                staged = (shared + n * tail) * page
                verifier.attention_index = torch.empty(
                    staged, device=device, dtype=torch.int32
                )
                table = torch.empty((n, num_pages), device=device, dtype=torch.int32)
                lengths = torch.empty(n, device=device, dtype=torch.int32)
                _virtual_indices[(triton.cdiv(max(staged, n * num_pages), 256),)](
                    verifier.paths,
                    verifier.depth,
                    verifier.attention_index,
                    table,
                    lengths,
                    prefix,
                    page,
                    tail,
                    verifier.max_path,
                    n,
                    256,
                )
                verifier.virtual_meta = replace(
                    attn_metadata,
                    max_query_len=1,
                    max_seq_len=prefix + verifier.max_path,
                    seq_lens=lengths,
                    query_start_loc=torch.arange(
                        n + 1, device=device, dtype=torch.int32
                    ),
                    block_table=table,
                    scheduler_metadata=None,
                )
            verifier.layers.append(("kv", pages, attn_metadata.slot_mapping))
            return original_attn(
                impl,
                layer,
                query,
                key,
                value,
                stage_kv(pages, attn_metadata.block_table, verifier.attention_index),
                verifier.virtual_meta,
                output,
                *args,
                **kw,
            )

        def stage_kv(pages, block_table, idx):
            size = pages.shape[1]
            if self.fused_kv:
                heads, width = pages.shape[2:]
                assert pages.stride(-1) == block_table.stride(-1) == 1
                scratch = pages.new_empty((idx.numel(), heads, width))
                _gather_kv[
                    (triton.cdiv(idx.numel(), 4), triton.cdiv(heads * width, 256))
                ](
                    pages,
                    block_table,
                    idx,
                    scratch,
                    size,
                    heads,
                    width,
                    *pages.stride()[:3],
                    256,
                    idx.numel(),
                    ROWS=4,
                )
            else:
                page_index = idx // size
                stride = block_table.stride(0)
                scratch = pages[
                    block_table[page_index // stride, page_index % stride].long(),
                    idx % size,
                ]
            return scratch.reshape(-1, size, *pages.shape[2:]).transpose(1, 2)

        def batch_attention_plan(meta, page, device):
            plans = []
            max_pages = max_seq = staged = 0
            for tokens, child in self.requests:
                shared, remainder = divmod(child.prefix, page)
                tail = triton.cdiv(remainder + child.max_path, page)
                max_pages = max(max_pages, shared + tail)
                max_seq = max(max_seq, child.prefix + child.max_path)
                plans.append((tokens, child, tail, staged, shared + child.n * tail))
                staged += shared + child.n * tail
            n = self.requests[-1][0].stop
            indices = torch.empty(staged * page, device=device, dtype=torch.int32)
            table = torch.empty((n, max_pages), device=device, dtype=torch.int32)
            lengths = torch.empty(n, device=device, dtype=torch.int32)
            for row, (tokens, child, tail, offset, num_pages) in enumerate(plans):
                _virtual_indices[
                    (triton.cdiv(max(num_pages * page, child.n * max_pages), 256),)
                ](
                    child.paths,
                    child.depth,
                    indices[offset * page :],
                    table[tokens],
                    lengths[tokens],
                    child.prefix,
                    page,
                    tail,
                    child.max_path,
                    child.n,
                    256,
                    max_pages,
                    offset,
                    row * meta.block_table.stride(0) * page,
                )
            self.attention_index = indices
            self.virtual_meta = replace(
                meta,
                max_query_len=1,
                max_seq_len=max_seq,
                seq_lens=lengths,
                query_start_loc=torch.arange(n + 1, device=device, dtype=torch.int32),
                block_table=table,
                scheduler_metadata=None,
            )

        def attn(impl, layer, query, key, value, kv_cache, meta, output, *args, **kw):
            if self.requests:
                pages = kv_cache.transpose(1, 2)
                if self.attention_index is None:
                    batch_attention_plan(meta, pages.shape[1], query.device)
                for tokens, child in self.requests:
                    child.layers.append(("kv", pages, meta.slot_mapping[tokens]))
                return original_attn(
                    impl,
                    layer,
                    query,
                    key,
                    value,
                    stage_kv(pages, meta.block_table, self.attention_index),
                    self.virtual_meta,
                    output,
                    *args,
                    **kw,
                )
            if self.active:
                return tree_attention(
                    self,
                    impl,
                    layer,
                    query,
                    key,
                    value,
                    kv_cache,
                    meta,
                    output,
                    *args,
                    **kw,
                )
            return original_attn(
                impl,
                layer,
                query,
                key,
                value,
                kv_cache,
                meta,
                output,
                *args,
                **kw,
            )

        def core(layer, mixed_qkv, b, a, core_attn_out):
            if self.requests:
                from vllm.forward_context import get_forward_context

                meta = get_forward_context().attn_metadata[layer.prefix]
                assert meta.num_spec_decodes == len(self.requests)
                assert meta.num_prefills == meta.num_decodes == 0
                if self.uniform is not None:
                    self.requests[0][1].gdn(
                        layer,
                        mixed_qkv,
                        b,
                        a,
                        core_attn_out,
                        self.graph_slots
                        or (meta.spec_state_indices_tensor, meta.num_accepted_tokens),
                        self.uniform,
                        self.requests,
                    )
                    return
                for row, (tokens, child) in enumerate(self.requests):
                    child.gdn(
                        layer,
                        mixed_qkv[tokens],
                        b[tokens],
                        a[tokens],
                        core_attn_out[tokens],
                        (
                            meta.spec_state_indices_tensor[row],
                            meta.num_accepted_tokens[row : row + 1],
                        ),
                    )
                return
            if self.active:
                return self.gdn(layer, mixed_qkv, b, a, core_attn_out)
            return original_gdn(layer, mixed_qkv, b, a, core_attn_out)

        DefaultModelState.prepare_inputs = inputs
        FlashAttentionImpl.forward = attn
        GDN._forward_core = core
        GDN.forward_cuda = gdn_forward
        Qwen3_5DecoderLayer.forward = decoder
        if self.merge_decoder_graphs:
            qwen.Qwen3_5Model.forward = model_forward
        GDN._can_use_fused_gdn_mtp_decode = lambda layer, meta: (
            not self.active and original_fused(layer, meta)
        )
