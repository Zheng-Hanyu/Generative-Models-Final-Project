"""C1 graph replay on either side of the variable-length target attention."""
import torch

from vllm.model_executor.models import qwen3_next


class AttentionGraphs:
    def __init__(self):
        self.entries = {}

    def run(self, layer, hidden, residual, positions, mlp_forward):
        attn = layer.self_attn
        key = layer, tuple(hidden.shape), tuple(positions.shape), residual is None
        entry = self.entries.get(key)
        args = (hidden, positions) if residual is None else (hidden, positions, residual)
        if entry is None:
            inputs = tuple(t.clone() for t in args)
            def project():
                x, pos, *r = inputs
                quant, normed, carry = layer.input_layernorm.forward_fused(
                    x, r[0] if r else None, attn.qkv_proj, write_y=False,
                )
                qkv, _ = attn.qkv_proj(normed if quant is None else quant)
                q, k, v, gate = attn._project_qkv_gate(qkv, pos)
                return q, k, v, gate, carry

            project()
            first = torch.cuda.CUDAGraph()
            with torch.cuda.graph(first):
                q, k, v, gate, carry = project()
            # Only the unfused attention op reads changing page tables and
            # appends KV commit records. It runs eagerly between the two graphs.
            attention_buffer = torch.empty_like(q)
            def finish():
                x = attention_buffer
                if gate is not None:
                    if not attn.use_fused_output_gate:
                        x = x * torch.sigmoid(gate)
                    elif qwen3_next.get_input_quant_key(attn.o_proj) == qwen3_next.kFp8StaticTensorSym:
                        scale = attn.o_proj.input_scale
                        x = qwen3_next.QuantizedActivation(
                            data=qwen3_next.fused_sigmoid_gate_mul(x, gate, scale),
                            scale=scale, orig_dtype=x.dtype, orig_shape=x.shape,
                            quant_key=qwen3_next.kFp8StaticTensorSym,
                        )
                    else:
                        x = qwen3_next.fused_sigmoid_gate_mul(x, gate)
                x, _ = attn.o_proj(x)
                quant, x, r = layer.post_attention_layernorm.forward_fused(
                    x, carry, layer.mlp.gate_up_proj,
                )
                return mlp_forward(layer.mlp, x if quant is None else quant), r
            finish()
            second = torch.cuda.CUDAGraph()
            with torch.cuda.graph(second):
                output = finish()
            entry = inputs, first, (q, k, v, gate, carry), attention_buffer, second, output
            self.entries[key] = entry
        inputs, first, projection, attention_buffer, second, output = entry
        torch._foreach_copy_(inputs, args)
        first.replay()
        q, k, v = projection[:3]
        attention_buffer.copy_(attn.attn(q, k, v))
        second.replay()
        return output
