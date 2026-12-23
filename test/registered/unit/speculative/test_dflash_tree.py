"""Unit tests for the DFlash2 draft-tree builder (greedy, lossless variant)."""
from __future__ import annotations

import pytest
import torch

from sglang.srt.speculative.dflash_tree import (
    build_greedy_tree,
    pack_xqa_tree_mask,
    tree_accept_greedy,
)


def _synth(bs=1, slots=15, k=16, seed=0):
    torch.manual_seed(seed)
    ids = torch.randint(0, 100, (bs, slots, k))
    scores = torch.randn(bs, slots, k, k)
    anchor = torch.arange(bs) + 7
    return ids, scores, anchor


def test_tree_is_connected_and_prefix_closed():
    ids, scores, anchor = _synth()
    t = build_greedy_tree(ids, scores, anchor, budget=16, top_b=3)
    parent = t["parent"][0].tolist()
    depth = t["depth"][0].tolist()
    assert parent[0] == -1 and depth[0] == 0
    assert t["node_token"][0][0] == int(anchor[0])
    # every non-root has a parent with a smaller index (topological order)
    for i in range(1, 16):
        assert 0 <= parent[i] < i
    # child depth = parent depth + 1
    for i in range(1, 16):
        assert depth[i] == depth[parent[i]] + 1
    assert int(t["valid"].sum()) == 16 * 1


def test_tree_ancestor_mask_is_ancestor_closure():
    ids, scores, anchor = _synth()
    t = build_greedy_tree(ids, scores, anchor, budget=16, top_b=3)
    par = t["parent"][0].tolist()
    am = t["anc_mask"][0].to(torch.int64)
    for i in range(16):
        # self is always visible
        assert am[i, i] == 1
        # ancestors: walk the parent chain
        anc = set()
        p = par[i]
        while p >= 0:
            anc.add(p)
            p = par[p]
        assert set(torch.nonzero(am[i], as_tuple=False).flatten().tolist()) == anc | {i}


def test_tree_mask_packs_like_xqa_causal_for_a_chain():
    """A pure-chain tree (parents i-1) must pack to the XQA causal mask."""
    torch.manual_seed(0)
    budget = 16
    parent = torch.tensor([[-1] + list(range(budget - 1))])
    depth = torch.zeros((1, budget), dtype=torch.int64)
    am = torch.zeros((1, budget, budget), dtype=torch.bool)
    for i in range(budget):
        am[0, i, : i + 1] = True
    packed = pack_xqa_tree_mask(am)
    assert packed.dtype == torch.uint16
    assert packed.shape == (1, budget, 2 * ((budget + 31) // 32))
    # bit k of row q = 1 for k <= q (lower triangular) for a chain
    u32 = packed.view(torch.uint32)[0, :, 0].tolist()
    for q in range(budget):
        expect = (1 << (q + 1)) - 1
        assert u32[q] == expect, (q, hex(u32[q]), hex(expect))


def test_tree_accept_greedy_matches_chain_acceptance():
    """With a chain tree, the greedy walk == compute_dflash_correct_drafts_and_bonus."""
    ids, scores, anchor = _synth()
    t = build_greedy_tree(ids, scores, anchor, budget=16, top_b=1)  # chain-ish
    # force a pure chain tree ordering for the comparison
    budget = 16
    node_token = torch.arange(100, 100 + budget).view(1, budget)
    parent = torch.tensor([[-1] + list(range(budget - 1))])
    pred = torch.arange(101, 101 + budget).view(1, budget)
    a, b = tree_accept_greedy(node_token, parent, pred)
    # node_token[0] = 100..115, pred[0] = 101..116 -> perfect chain acceptance
    assert int(a[0]) == budget - 1
    assert int(b[0]) == int(pred[0][budget - 1])


def test_tree_accept_greedy_needs_matching_child():
    # root token 500, child token 600 at depth 1; target predicts 601 -> stop
    node_token = torch.tensor([[500, 600, 700]])
    parent = torch.tensor([[-1, 0, 1]])
    pred = torch.tensor([[601, 702, 703]])
    a, b = tree_accept_greedy(node_token, parent, pred)
    assert int(a[0]) == 0 and int(b[0]) == 601
