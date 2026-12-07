"""C1 sparse terminal-write scoring with a cached vocabulary projection."""
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F


class FastScores:
    def __init__(self, spec):
        model = spec.model.model
        inj = model.injection
        raw = model.transfer_codebook
        self.heads = {}
        gate_w = inj.predecessor_gate.weight.float()
        msg_w = inj.message.weight.float()
        merged = torch.cat((gate_w, msg_w))
        self.gate_size = gate_w.size(0)
        self.projected = torch.empty((len(raw), len(merged)), device=raw.device, dtype=torch.bfloat16)
        for start in range(0, len(raw), 4096):
            feat = raw[start:start + 4096].float() * math.sqrt(inj.transfer_dim)
            self.projected[start:start + len(feat)] = F.linear(feat, merged)
        self.fp8_weight = None

    def prepare(self, spec, mode):
        lm = spec.model.lm_head.weight
        proc = spec.model.logits_processor
        if spec.model.lm_head.tp_size != 1 or proc.scale != 1.0 or proc.soft_cap is not None:
            raise ValueError("Fast scoring requires unscaled TP1 DSpine logits.")
        if mode != "graph-fast-cache" and not mode.startswith("graph-fast-v") and self.fp8_weight is None:
            maxv = 448.
            # One weight scale preserves the GEMM's tensor-core layout.
            self.fp8_scale = lm.abs().amax().float().clamp_min(1e-12) / maxv
            self.fp8_weight = torch.empty_like(lm, dtype=torch.float8_e4m3fn)
            for start in range(0, len(lm), 4096):
                w = lm[start:start + 4096]
                self.fp8_weight[start:start + len(w)] = (w.float() / self.fp8_scale).clamp(-maxv, maxv)
        if mode.startswith("graph-fast-v") and mode not in self.heads:
            count = int(mode.removeprefix("graph-fast-v"))
            source = json.loads(Path(os.environ["TREE_VOCAB_TRAIN"]).read_text())
            extra = {int(t) for req in source.values() for field in ("prompt", "tokens") for t in req[field]}
            vocab = sorted(set(range(count)) | {i for i in extra if 0 <= i < proc.org_vocab_size})
            rows = torch.tensor(vocab, device=lm.device)
            self.heads[mode] = rows, lm[rows]

    def _project_vocab(self, h, vocab):
        flat = h.flatten(0, -2) if h.ndim > 2 else h
        padded = F.pad(flat, (0, 0, 0, (-len(flat)) % 16))
        scale = padded.abs().amax().float().clamp_min(1e-12) / 448.
        x = (padded.float() / scale).clamp(-448., 448.).to(torch.float8_e4m3fn)
        logits = torch._scaled_mm(x, self.fp8_weight.T, scale_a=scale, scale_b=self.fp8_scale,
                                  out_dtype=torch.bfloat16)
        return logits[:len(flat), :vocab].reshape(*h.shape[:-1], vocab)

    def _write(self, backbone, pre, receiver, parents):
        inj = backbone.injection
        projected = self.projected[parents.long()]
        pg, msg = projected.split((self.gate_size, projected.size(-1) - self.gate_size), -1)
        gate = torch.sigmoid(inj.receiver_gate(receiver).float()[:, None] + pg.float() + inj.gate_bias.float())
        update = F.linear((msg.float() * gate).to(pre.dtype), inj.writes[-1].weight)
        new = pre.float()[:, None] + inj.rms(pre)[:, None] * update.float()
        new *= torch.rsqrt(new.square().mean(-1, keepdim=True) + backbone.norm.variance_epsilon)
        new = (new * backbone.norm.weight).to(pre.dtype)
        return new

    def __call__(self, spec, states, width, mode):
        hidden, pre = states
        steps = spec.num_speculative_steps
        index = spec.sample_indices[:steps]
        hidden, pre = hidden[index], pre[index]
        backbone = spec.model.model
        inj = backbone.injection
        head = spec.model.lm_head
        receiver = inj.project(len(backbone.layers)-1, pre)
        anchor = spec.input_buffers.input_ids[:1].view(1, 1)
        vocab = spec.model.logits_processor.org_vocab_size
        if mode in self.heads:
            rows, reduced = self.heads[mode]
            unary, local = F.linear(hidden, reduced).topk(width)
            ids = rows[local]
        elif mode == "graph-fast-cache":
            ids, unary = spec.model.logits_processor.get_top_k_tokens(head, hidden, width)
        else:
            base = self._project_vocab(hidden, vocab)
            unary, ids = base.topk(width)
            if mode.startswith("graph-fast-bridge"):
                count = int(mode[-1])
                pilots = torch.cat((anchor.expand(1, count), ids[:-1, :count]), 0)
                # A parent can retrieve tokens outside the unary shortlist.
                refinements = self._write(backbone, pre, receiver, pilots)
                conditional = self._project_vocab(refinements, vocab)
                conditional = conditional - conditional.amax(-1, keepdim=True)
                # Approximate parent prior and a modest preference for the unary rank.
                prior = unary[:-1, :count] - unary[:-1, :1]
                prior = torch.cat((torch.zeros_like(unary[:1, :count]), prior), 0)
                alternative = (conditional + prior[:, :, None]).amax(1)
                joint = torch.maximum(base - unary[:, :1], alternative - 0.5)
                ids = joint.topk(width).indices
                unary = base.gather(-1, ids)
        parents = torch.cat((anchor.expand(1, 16), ids[:-1, :16]), dim=0)
        new = self._write(backbone, pre, receiver, parents)
        exact = torch.bmm(new, head.weight[ids].transpose(1, 2)).float()
        fallback = unary.float()[:, None].expand(-1, width - 16, -1)
        return ids[None], torch.cat((exact, fallback), 1)[None]
