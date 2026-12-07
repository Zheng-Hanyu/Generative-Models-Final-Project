"""Sparse penultimate-layer residual correction for DSpine side branches."""

import torch
import torch.nn.functional as F


class PenultimateRepair:
    def __init__(self, model):
        self.model = model
        self.injection = model.injection
        self.layer = len(model.layers) - 2
        self.strength = 0.0
        self.states = None
        self.ancestor = False
        self.correction = None
        self.value_output = None
        self.injection.register_forward_hook(self.capture)

    def capture(self, module, args, output):
        layer, before = args
        if self.strength and layer == self.layer:
            self.states = before, output

    def delta(self, candidate_ids, sample_indices, final_pre_injection, lm_head):
        """Approximate propagation through the final decoder block by identity."""
        if self.states is None:
            raise RuntimeError("No penultimate DSpine injection was captured")
        before, after = self.states
        self.states = None
        batch, steps, width = candidate_ids.shape
        if steps < 2 or width < 2:
            return None
        alternate_ids = candidate_ids[:, :-1, 1 : min(4, width)]
        receiver_indices = sample_indices.view(batch, steps)[:, 1:]
        receivers = before[receiver_indices]
        receiver_features = self.injection.project(self.layer, receivers)
        actual_parent_features = self.injection.token_features(
            self.model.transfer_codebook, alternate_ids
        )
        replaced = self.injection.write(
            self.layer,
            receivers[:, :, None, :],
            receiver_features[:, :, None, :],
            actual_parent_features,
        )
        if self.ancestor:
            self.correction = self.ancestor_scores(
                candidate_ids, final_pre_injection, lm_head,
                after[receiver_indices], replaced,
            )
            return None
        # Cast before subtraction so the transported delta retains precision.
        delta = replaced.float() - after[receiver_indices].unsqueeze(-2).float()
        return delta.mul_(self.strength)


    def ancestor_scores(self, ids, receiver, lm_head, before, after):
        """Approximate the last attention layer's response to a changed value."""
        layer = self.model.layers[-1]
        attn = layer.self_attn
        if self.value_output is None:
            # At TP=1 each KV head is shared by consecutive query heads.
            rows = attn.o_proj.weight
            self.value_output = rows.reshape(
                rows.size(0), attn.num_kv_heads, -1, attn.head_dim
            ).sum(dim=2).reshape(rows.size(0), attn.kv_size).contiguous()

        before = layer.input_layernorm(before[:, :-1])
        after = layer.input_layernorm(after[:, :-1].contiguous())
        delta = after - before[:, :, None, :]
        value_weight = attn.qkv_proj.weight[-attn.kv_size :]
        update = F.linear(F.linear(delta, value_weight), self.value_output).float()

        # Transport only the value term through the output projection. Account
        # for final RMS normalization with its first-order directional derivative.
        receiver = receiver[:, 2:].float()
        mean_square = receiver.square().mean(dim=-1, keepdim=True)
        variance = mean_square + self.model.norm.variance_epsilon
        radial = (update * receiver[:, :, None]).mean(dim=-1, keepdim=True)
        radial = radial / variance[:, :, None]
        update = (update - radial * receiver[:, :, None]) * variance.rsqrt()[:, :, None]
        update = update * self.model.norm.weight
        candidate_weights = lm_head.weight[ids[:, 2:]]
        adjustment = torch.einsum(
            "bsrh,bskh->bsrk", update.to(candidate_weights.dtype), candidate_weights
        ).float()
        adjustment.mul_(self.strength).clamp_(-1.5, 1.5)
        return F.pad(adjustment, (0, 0, 0, 0, 2, 0))
