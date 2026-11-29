"""Compare the GPU tree builder and branch-local GDN states with independent path oracles."""

import argparse
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from commit import select_and_commit, select_and_commit_batch
from packed import PackedVerifier, _gather_kv
from run import OUT
from trees import Tree


def check_kv_gather():
    # Exercise non-contiguous physical pages and repeated ancestors in sibling paths.
    pages = torch.randn(5, 3, 4, 128, device="cuda", dtype=torch.bfloat16).transpose(
        1, 2
    )
    table = torch.tensor([[4, 0, 3]], device="cuda", dtype=torch.int32)
    indices = torch.tensor([[0, 1, 5, 9], [0, 1, 6, 10]], device="cuda")
    actual = pages.new_empty((indices.numel(), 3, 128))
    _gather_kv[(indices.numel(), 2)](
        pages, table, indices, actual, 4, 3, 128, *pages.stride()[:3], 256
    )
    expected = pages[table[0, indices // 4].long(), indices % 4]
    assert torch.equal(actual.view_as(expected), expected)
    actual.fill_(float("nan"))
    # Six rows exercise the partial final CTA of the four-row gather.
    _gather_kv[(2, 2)](
        pages,
        table,
        indices,
        actual,
        4,
        3,
        128,
        *pages.stride()[:3],
        256,
        indices.numel(),
        ROWS=4,
    )
    assert torch.equal(actual.view_as(expected), expected)


def check_batched_wy(tree, layer, raw, b, a, conv, cache, slots, previous, predictions):
    n = raw.shape[0]
    cache_slots = cache.shape[0]
    tokens = slice(0, n), slice(n, 2 * n)
    raw = torch.cat((raw, raw.roll(1, 0)))
    b = torch.cat((b, b.roll(2, 0)))
    a = torch.cat((a, a.roll(3, 0)))
    slots = torch.cat((slots, slots.roll(1, 1) + cache_slots))
    previous = torch.cat((previous, previous + 1))
    tree_batch = Tree(
        torch.cat((tree.tokens, tree.tokens + n + 2)),
        tree.parents.repeat(2, 1),
        tree.depths.repeat(2, 1),
    )
    trees = [
        Tree(
            tree_batch.tokens[i : i + 1],
            tree_batch.parents[i : i + 1],
            tree_batch.depths[i : i + 1],
        )
        for i in range(2)
    ]
    preds = torch.cat((predictions, predictions + n + 2))
    spec_batch = SimpleNamespace(
        num_scheduled_tokens=[n, n],
        query_start_loc_np=[0, n, 2 * n],
        num_computed_tokens_np=[233, 17],
    )
    conv = torch.cat((conv, conv.flip(0)))
    cache = torch.cat((cache, cache.flip(0)))
    pages = torch.arange(2 * 128 * 2, device=raw.device, dtype=torch.bfloat16).reshape(
        2, 128, 1, 2
    )
    batched, serial = PackedVerifier(), [PackedVerifier(), PackedVerifier()]
    batched.begin_batch(spec_batch, trees)
    for i, verifier in enumerate(serial):
        verifier.begin_request(n, spec_batch.num_computed_tokens_np[i], trees[i])
    actual = raw.new_empty((2 * n, layer.num_v_heads, layer.head_v_dim))
    expected = torch.empty_like(actual)
    baseline_conv, baseline_cache, baseline_pages = (
        conv.clone(),
        cache.clone(),
        pages.clone(),
    )
    layer.kv_cache = conv, cache
    batched.children[0].gdn(
        layer, raw, b, a, actual, (slots, previous), batched.uniform, batched.requests
    )
    assert torch.equal(conv, baseline_conv) and torch.equal(cache, baseline_cache)
    layer.kv_cache = baseline_conv, baseline_cache
    for i, (verifier, rows) in enumerate(zip(serial, tokens, strict=True)):
        verifier.gdn(
            layer,
            raw[rows],
            b[rows],
            a[rows],
            expected[rows],
            (slots[i], previous[i : i + 1]),
        )
        loc = torch.arange(n, dtype=torch.int64, device=raw.device) + i * 128
        verifier.layers.append(("kv", baseline_pages, loc))
        batched.children[i].layers.append(("kv", pages, loc))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    first = batched.children[0]
    paths, out, count, rejected = select_and_commit_batch(
        tree_batch,
        n,
        preds,
        batched.uniform[2],
        [v.layers for v in batched.children],
        first.gdn_shape,
        first.max_path,
    )
    for i, (verifier, rows) in enumerate(zip(serial, tokens, strict=True)):
        p, y, c, r = verifier.commit(preds[rows])
        for left, right in zip(
            (paths[i], out[i], count[i], rejected[i]),
            (p, y[0], c[0], r[0]),
            strict=True,
        ):
            assert torch.equal(left, right)
    for left, right in (
        (conv, baseline_conv),
        (cache, baseline_cache),
        (pages, baseline_pages),
    ):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    return actual.numel()


def check_leaf_outputs():
    """Every node has one emitting leaf, including bit 31 and truncated trees."""
    verifier = PackedVerifier()
    for n in range(1, 33):
        for parents in (
            [-1] + [0] * (n - 1),
            [-1] + [(i - 1) // 2 for i in range(1, n)],
            [-1] + [min(i - 1, 15) for i in range(1, n)],
        ):
            paths = []
            for node, parent in enumerate(parents):
                paths.append((paths[parent] if node else []) + [node])
            ids = torch.arange(n, device="cuda")[None]
            tree = Tree(
                ids,
                ids.new_tensor([parents]),
                ids.new_tensor([[len(path) - 1 for path in paths]]),
            )
            verifier.begin_request(n, 19, tree)
            owners = [0] * n
            for node in range(n):
                leaf = max(i for i, path in enumerate(paths) if node in path)
                owners[leaf] |= 1 << node
            assert [m & 0xFFFFFFFF for m in verifier.bits.flatten().tolist()] == owners


def check_tree_wy():
    """Check that rounding refinement and the accepted state agree bitwise."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from dev.tree_study.reference import ReferenceVerifier

    check_leaf_outputs()
    torch.manual_seed(20261128)
    device = "cuda"
    h, hv, k, v = 16, 48, 128, 128
    width = 2 * h * k + hv * v
    results = []
    for n in (8, 16, 32, 64, 128):
        parents = [-1] + [
            i - 1 if i < min(n, 17) and n >= 64 else (i - 1) // 2 for i in range(1, n)
        ]
        depths = [0]
        for i in range(1, n):
            if depths[parents[i]] == 16:
                parents[i] = parents[parents[i]]
            depths.append(depths[parents[i]] + 1)
        ids = torch.arange(n, device=device)[None]
        tree = Tree(
            ids,
            torch.tensor([parents], device=device),
            torch.tensor([depths], device=device),
        )
        batch = SimpleNamespace(
            num_tokens=n, num_draft_tokens=n - 1, num_computed_tokens_np=[233]
        )
        slots = torch.randperm(n + 1, device=device, dtype=torch.int32)[None]
        previous = torch.tensor([2], device=device, dtype=torch.int32)
        meta = SimpleNamespace(
            spec_state_indices_tensor=slots, num_accepted_tokens=previous
        )
        context = SimpleNamespace(attn_metadata={"test": meta})
        raw = torch.randn((n, width), device=device, dtype=torch.bfloat16)
        weight = torch.randn((width, 1, 4), device=device, dtype=torch.bfloat16) * 0.2
        b, a = torch.randn((2, n, hv), device=device, dtype=torch.bfloat16)
        decay = torch.randn(hv, device=device)
        dt = torch.randn(hv, device=device, dtype=torch.bfloat16)
        conv = torch.randn((n + 1, width, n + 4), device=device, dtype=torch.bfloat16)
        initial = torch.randn((n + 1, hv, v, k), device=device) * 0.03
        cache = initial.clone()
        shadow = initial.clone()
        layer = SimpleNamespace(
            prefix="test",
            kv_cache=(conv, cache),
            conv1d=SimpleNamespace(weight=weight, bias=None),
            num_k_heads=h,
            num_v_heads=hv,
            head_k_dim=k,
            head_v_dim=v,
            tp_size=1,
            A_log=decay,
            dt_bias=dt,
        )
        actual = raw.new_empty((n, hv, v))
        expected = torch.empty_like(actual)
        wy = PackedVerifier() if n <= 32 else ReferenceVerifier()
        snapshots = ReferenceVerifier(snapshot=True)
        with (
            patch("vllm.forward_context.get_forward_context", return_value=context),
            patch(
                "vllm.model_executor.layers.mamba.mamba_utils.is_conv_state_dim_first",
                return_value=True,
            ),
        ):
            wy.begin(batch, tree)
            wy.gdn(layer, raw, b, a, actual)
            assert torch.equal(cache, initial), n
            layer.kv_cache = (conv, shadow)
            snapshots.begin(batch, tree)
            snapshots.gdn(layer, raw, b, a, expected)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        path = [max(range(n), key=depths.__getitem__)]
        while path[-1]:
            path.append(parents[path[-1]])
        path.reverse()
        predictions = torch.full((n,), n + 1, device=device, dtype=torch.int64)
        for src, dst in itertools.pairwise(path):
            predictions[src] = dst
        pages = torch.zeros((1, 128, 1, 2), device=device, dtype=torch.bfloat16)
        wy.layers.append(("kv", pages, ids[0]))
        picked, _, count, _ = select_and_commit(
            tree,
            n,
            predictions,
            wy.window,
            wy.layers,
            gdn_shape=wy.gdn_shape,
            max_path=wy.max_path,
        )
        assert count.item() == len(path) and picked[: len(path)].tolist() == path
        torch.testing.assert_close(
            cache[slots[0, len(path) - 1]],
            shadow[slots[0, path[-1]]],
            rtol=0,
            atol=0,
        )
        result = {"nodes": n, "bf16_elements": actual.numel(), "committed": len(path)}
        if n <= 32:
            with patch(
                "vllm.model_executor.layers.mamba.mamba_utils.is_conv_state_dim_first",
                return_value=True,
            ):
                result["batched_bf16_elements"] = check_batched_wy(
                    tree, layer, raw, b, a, conv, initial, slots, previous, predictions
                )
        results.append(result)
    print(results)
    (OUT / "tree-wy-kernels.json").write_text(json.dumps(results, indent=2) + "\n")


def check_small_engineering():
    ids = torch.tensor([[9, 10, 11]], device="cuda")
    fork = Tree(ids, ids.new_tensor([[-1, 0, 0]]), ids.new_tensor([[0, 1, 1]]))
    chain = Tree(ids, ids.new_tensor([[-1, 0, 1]]), ids.new_tensor([[0, 1, 2]]))

    # Distinct routes and request prefixes must survive a batched layout.
    trees = [fork, chain, fork, chain]
    batch = SimpleNamespace(
        num_scheduled_tokens=[3] * 4,
        query_start_loc_np=list(range(0, 13, 3)),
        num_computed_tokens_np=[19, 21, 23, 25],
    )
    serial, batched = PackedVerifier(), PackedVerifier()
    batched.graph_shrink = True
    serial.begin_batch(batch, trees)
    batched.begin_batch(batch, trees)
    for a, b in zip(serial.uniform[:4], batched.uniform[:4], strict=True):
        # Only path entries through each node's depth are defined.
        if a is serial.uniform[3]:
            live = (
                torch.arange(a.shape[-1], device=a.device)
                <= serial.uniform[0][..., None]
            )
            a, b = a[live], b[live]
        assert torch.equal(a, b)

    print("batched layout matches request-local layout")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree-wy", action="store_true")
    parser.add_argument("--small-engineering", action="store_true")
    args = parser.parse_args()
    if args.small_engineering:
        check_kv_gather()
        check_small_engineering()
    elif args.tree_wy:
        check_tree_wy()
    else:
        check_kv_gather()
