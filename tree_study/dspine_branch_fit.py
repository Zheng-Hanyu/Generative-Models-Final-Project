"""Fit path-conditioned calibration from independently verified training trees."""
import json
from pathlib import Path

import torch


def observe(lattice, tree, target, only_reached=False):
    ids, logp = lattice
    ids, logp = ids[0], logp[0]
    steps, k = ids.shape
    depth = tree.depths[0]
    parent = tree.parents[0].clamp_min(0)
    token = tree.tokens[0]
    incoming = ids[(depth - 1).clamp_min(0)]
    sender = (incoming == token[:, None]).long().argmax(-1)
    sender = torch.where(depth == 0, 0, sender)
    position = depth.clamp_max(steps - 1)
    rows = logp[position, sender]
    order = rows.argsort(dim=-1, descending=True, stable=True)
    names = ids[position].gather(1, order)
    probability = rows.gather(1, order).exp()
    # Pointer doubling identifies the first deviation in each actual ancestry.
    fork = (depth > 0) & (token != names[parent, 0])
    first = torch.where(fork, depth, steps + 1)
    ancestor = parent
    for _ in range(steps.bit_length()):
        first = torch.minimum(first, first[ancestor])
        ancestor = ancestor[ancestor]
    age = (depth - first + 1).clamp(0, 2)
    confidence = (probability[:, 0] >= .50).long() + (probability[:, 0] >= .85).long()
    depth_bin = (depth >= 3).long() + (depth >= 7).long()
    bucket = (depth_bin * 3 + age) * 3 + confidence
    correct = (names == target[:, None]).float()
    def grouped(matrix):
        return torch.stack((matrix[:, 0], matrix[:, 1:3].sum(1),
                            matrix[:, 3:8].sum(1), matrix[:, 8:].sum(1)), dim=-1)
    values = torch.cat((grouped(correct), grouped(probability)), dim=-1)
    active = depth < steps
    if only_reached:
        visited = (depth == 0) | (token == target[parent])
        ancestor = parent
        for _ in range(steps.bit_length()):
            visited = visited & visited[ancestor]
            ancestor = ancestor[ancestor]
        active &= visited
    values *= active[:, None]
    return torch.zeros((27, 8), device=rows.device).index_add_(0, bucket, values)


def load_table(path, policy, device):
    data = json.loads(Path(path).read_text())
    if data["shape"] != [3, 3, 3, 8] or data["policy"] != "graph-soft" or data["top_k"] != 64:
        raise ValueError("Expected 64-candidate graph-soft calibration data")
    stats = torch.tensor(data["sums"], device=device).view(3, 3, 3, 8)
    hits, expected = stats.split(4, dim=-1)
    pooled_hits, pooled_mass = hits.sum(1, keepdim=True), expected.sum(1, keepdim=True)
    freq = pooled_mass / pooled_mass.sum(-1, keepdim=True).clamp_min(1)
    pseudo = 64 * freq + 1
    gain = (pooled_hits + pseudo) / (pooled_mass + pseudo)
    pooled_gain = gain
    if policy != "graph-fit-row":
        # Partial pooling. A rare branch bucket shrinks toward its
        # depth- and confidence-matched estimate across all histories.
        pseudo = 96 * freq + 1
        gain = (hits + pseudo * gain) / (expected + pseudo)
    if policy == "graph-fit-relative":
        gain = gain / pooled_gain
    gains = gain.log().clamp(-1.25, 1.25).expand(3, 3, 3, 4)
    if policy == "graph-fit-half":
        gains = .5 * gains
    return gains.contiguous()
