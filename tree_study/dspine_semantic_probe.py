"""Grandparent-conditioned residual over a frozen DSpine successor shortlist."""
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F


class SemanticProbe:
    def __init__(self, raw_codebook, weights=None):
        # Fix the projection before observing any evaluation labels.
        width = 32
        cols = torch.arange(width, device=raw_codebook.device) * (raw_codebook.size(1) // width)
        self.codes = F.normalize(raw_codebook.index_select(1, cols).float(), dim=-1) * math.sqrt(width)
        self.weights = None if weights is None else torch.tensor(weights, device=self.codes.device)
        self.records = []

    def delta(self, ids, shuffle=False):
        # Depth d+1 uses the grandparent candidate from shortlist d-2.
        gp = ids[:, 1:-2, 1:9]
        if shuffle:
            gp = gp.roll(1, dims=-1)
        ref = ids[:, 1:-2, :1]
        candidates = ids[:, 3:]
        direction = self.codes[gp] - self.codes[ref]
        values = torch.einsum("bsgf,bskf->bsgk", direction * self.weights[:-1], self.codes[candidates])
        repeat = (gp[..., None] == candidates[:, :, None]).float() - (ref[..., None] == candidates[:, :, None]).float()
        values = values + self.weights[-1] * repeat
        return F.pad(values.clamp(-1.5, 1.5), (0, 0, 0, 0, 3, 0))

    def observe(self, lattice, tree, target):
        ids, edges = (t[0] for t in lattice)
        steps, k = ids.shape
        depth, token = tree.depths[0], tree.tokens[0]
        parent = tree.parents[0].clamp_min(0)
        idx = torch.arange(len(depth), device=depth.device)
        gp = token[parent]
        gp_row = ids[(depth - 2).clamp(0, steps - 1)]
        ref = gp_row[:, 0]
        candidates = ids[depth.clamp_max(steps - 1)]
        hit = candidates == target[:, None]
        use = ((depth >= 3) & (depth < steps) & (gp_row[:, 1:9] == gp[:, None]).any(1) & hit.any(1))
        sender = (ids[(depth - 1).clamp_min(0)] == token[:, None]).long().argmax(1)
        row = edges[depth.clamp_max(steps - 1), sender]
        label = hit.long().argmax(1)
        # Same tree, depth and parent token, different eligible grandparent.
        # No target label participates in the pairing.
        paired = ((depth[:, None] == depth) & (token[:, None] == token)
                  & (gp[:, None] != gp) & use[:, None]
                  & (gp_row[:, 1:9] == gp[:, None]).any(1)[None, :])
        swap = torch.where(paired.any(1), paired.long().argmax(1), idx)
        on_path = (idx == 0) | (token == target[parent])
        ancestor = parent
        for _ in range(steps.bit_length()):
            on_path = on_path & on_path[ancestor]
            ancestor = ancestor[ancestor]
        vals = (candidates[use], gp[use], ref[use], row[use], label[use], on_path[use],
                gp[swap[use]], paired.any(1)[use], label[swap[use]], hit.any(1)[swap[use]])
        self.records.append(vals)

    def finish(self, mode, directory):
        if not self.records:
            return {}
        ids, gp, ref, base, label, reached, alt, pair, alt_label, alt_hit = (torch.cat(col) for col in zip(*self.records))
        self.records.clear()
        if not len(label):
            return {}
        base = base.float()
        coded = self.codes[ids]
        def features(sender):
            interactions = (self.codes[sender] - self.codes[ref])[:, None] * coded
            repeat = (ids == sender[:, None]).float() - (ids == ref[:, None]).float()
            return torch.cat((interactions, repeat[..., None]), dim=-1)
        x = features(gp)
        x_alt = features(alt)
        discordant = pair & alt_hit & (label != alt_label)
        sample = torch.arange(len(label), device=x.device)
        # Scores shared by both ancestors cancel in this difference of
        # log-odds. Use only observed, different target tokens in a matched row.
        contrast = (x[sample, label] - x[sample, alt_label]
                    - x_alt[sample, label] + x_alt[sample, alt_label])[discordant]
        if mode in ("fit", "fit-pair"):
            # All labels come from verified training trees. Full-batch ridge
            # regularizes the 33 coefficients of the diagonal bilinear model.
            w = torch.zeros(x.size(2), device=x.device)
            m, v = torch.zeros_like(w), torch.zeros_like(w)
            observed = F.one_hot(label, x.size(1)).float()
            for step in range(1, 81):
                logits = base + (x @ w)
                error = logits.softmax(1) - observed
                grad = torch.einsum("nk,nkf->f", error, x) / len(label) + 0.25 * w
                if mode == "fit-pair" and len(contrast):
                    grad -= .25 * (torch.sigmoid(-(contrast @ w))[:, None] * contrast).mean(0)
                m.lerp_(grad, .1)
                v.lerp_(grad.square(), .001)
                w -= .015 * (m / (1 - .9**step)) / ((v / (1 - .999**step)).sqrt() + 1e-8)
            self.weights = w
            train_ids = list(json.loads((directory / "ar.json").read_text()))
            (directory / "semantic.json").write_text(json.dumps(dict(weights=w.tolist(), prompts=train_ids)))
        w = self.weights
        original = base
        corrected = base + (x @ w).clamp(-1.5, 1.5)
        permuted = base + (x_alt @ w).clamp(-1.5, 1.5)
        def stats(mask):
            if not mask.any():
                return {"n": 0}
            y = label[mask]
            def score(scores):
                part = scores[mask]
                return {"nll": F.cross_entropy(part, y).item(),
                        "top1": (part.argmax(1) == y).float().mean().item()}
            return dict(n=int(mask.sum()), base=score(original), path=score(corrected), swapped=score(permuted))
        return dict(all=stats(torch.ones_like(pair)), reached=stats(reached), matched=stats(pair), discordant=stats(discordant),
                    pair_margin=(float((contrast @ w).mean()) if len(contrast) else None))


def read_weights():
    return json.loads(Path(os.environ["TREE_SEMANTIC_WEIGHTS"]).read_text())["weights"]
