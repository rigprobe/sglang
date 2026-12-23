"""DFlash2 draft tree: greedy path-probability tree from the selector lattice.

Official Liquid DFlash2 semantics (lfm3-dflash2 blog):
  * each candidate gets a path score = parent path score x conditional
    probability given the parent
  * the tree's nodes are the K candidates with the highest path probability
    across the block (K = node budget), which always form a connected tree
    because a child never outscores its parent
  * the target verifies the tree in one pass with an ancestor-only attention
    mask: each node sees the prompt and its own ancestors, never siblings.

This module implements the greedy (deterministic) variant only, which is the
lossless one: a node is accepted only when the target argmax along the tree
matches it.  Sampled tree verification needs a rejection-sampling scheme and is
out of scope here.
"""

from __future__ import annotations

import torch

TREE_MASK_PAD = False


def _cond_probs(scores: torch.Tensor) -> torch.Tensor:
    """Softmax conditional probabilities over the child candidate axis.

    ``scores`` is ``[batch, slots, K, K]`` (parent candidate rank x child rank)
    as produced by ``CandidateSelector.build_lattice`` (unnormalised logits).
    """
    return torch.softmax(scores.float(), dim=-1)


def build_greedy_tree(
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    *,
    budget: int,
    top_b: int = 3,
) -> dict[str, torch.Tensor]:
    """Greedy highest-path-probability tree of ``budget`` nodes.

    Parameters
    ----------
    candidate_ids : ``[batch, slots, K]`` int64
    scores : ``[batch, slots, K, K]`` float
        ``scores[b, e, p, c]`` is the transition score for candidate rank ``p``
        at slot ``e-1`` (or the anchor for ``e == 0``) to candidate rank ``c``
        at slot ``e``.
    anchor_token_ids : ``[batch]`` int64
        The token already verified (the bonus token), i.e. the tree root is the
        anchor itself.
    budget : int
        Total number of tree nodes including the root (K in the blog post).

    Returns
    -------
    dict with per-batch tensors (padded to ``budget``):
      ``node_token`` [batch, budget]  token id of the node (root = anchor)
      ``parent`` [batch, budget]      index into the node axis (root -> -1)
      ``depth`` [batch, budget]       depth from the root (root = 0)
      ``draft_tokens`` [batch, budget] same as node_token (tree's token ids)
      ``anc_mask`` [batch, budget, budget] bool allow-mask (True = can attend)
      ``valid`` [batch, budget] bool
    """
    bs, slots, top_k = candidate_ids.shape
    budget = int(budget)
    if budget < 1:
        raise ValueError(f"tree budget must be >= 1, got {budget}")
    device = candidate_ids.device

    node_token = torch.zeros((bs, budget), dtype=torch.int64, device=device)
    parent = torch.full((bs, budget), -1, dtype=torch.int64, device=device)
    depth = torch.zeros((bs, budget), dtype=torch.int64, device=device)
    valid = torch.zeros((bs, budget), dtype=torch.bool, device=device)
    # ancestor allow-mask: row = query node, col = key node
    anc_mask = torch.zeros((bs, budget, budget), dtype=torch.bool, device=device)

    node_token[:, 0] = anchor_token_ids
    valid[:, 0] = True
    anc_mask[:, 0, 0] = True

    cond = _cond_probs(scores)  # [bs, slots, K, K]
    # Path probabilities are accumulated in log space (float64 for stability).
    log_path = torch.full((bs, budget), float("-inf"), dtype=torch.float64,
                          device=device)
    log_path[:, 0] = 0.0

    for b in range(bs):
        # ---- greedy best-first tree expansion -------------------------------
        # frontier entries: (log_prob, depth, slot, cand_rank, parent_node_idx)
        frontier = []
        n_nodes = 1  # node 0 = root (anchor)
        # children of the root: slot 0, all K candidates (the anchor is the pred)
        s0 = cond[b, 0].max(dim=0).values  # over parent axis (anchor has 1 pseudo-rank)
        s0 = cond[b, 0][0]  # row 0 = "anchor" parent rank
        for c in range(top_k):
            frontier.append((float(s0[c].log().clamp_min(-1e30)), 1, 0, c, 0))

        while n_nodes < budget and frontier:
            # pop max log-prob (stable: ties -> first inserted)
            best = max(range(len(frontier)), key=lambda i: (frontier[i][0], -frontier[i][1]))
            lp, d, e, c, pnode = frontier.pop(best)
            n_nodes_new = n_nodes
            node_token[b, n_nodes_new] = candidate_ids[b, e, c]
            parent[b, n_nodes_new] = pnode
            depth[b, n_nodes_new] = d
            valid[b, n_nodes_new] = True
            log_path[b, n_nodes_new] = lp
            # ancestors: parent's ancestors + parent itself
            anc_mask[b, n_nodes_new, :n_nodes_new] = anc_mask[b, pnode, :n_nodes_new]
            anc_mask[b, n_nodes_new, n_nodes_new] = True
            n_nodes = n_nodes_new + 1
            # expand children of this node (slot e+1)
            if e + 1 < slots:
                row = cond[b, e + 1, c]  # [K] conditional over child ranks
                k2 = min(top_k, max(1, int(top_b)))
                vals, idxs = torch.topk(row, k2)
                for j in range(k2):
                    frontier.append(
                        (lp + float(vals[j].log().clamp_min(-1e30)),
                         d + 1, e + 1, int(idxs[j]), n_nodes_new)
                    )
        # pad leftover nodes with a self-referencing valid=False row
        if n_nodes < budget:
            pass

    return {
        "node_token": node_token,
        "parent": parent,
        "depth": depth,
        "anc_mask": anc_mask,
        "valid": valid,
    }


def tree_positions(node_token_batch: torch.Tensor, depth: torch.Tensor,
                   base_position: torch.Tensor) -> torch.Tensor:
    """Absolute positions for the tree nodes: base + depth."""
    return base_position[:, None] + depth


def pack_xqa_tree_mask(anc_mask: torch.Tensor) -> torch.Tensor:
    """Pack a tree ancestor allow-mask into the XQA speculative-decode uint16 mask.

    XQA mask argument is a packed bitmask of shape
    [bs, q_len, ceil(q_len / 32)] (viewed as uint16): bit k of row q is 1
    when query q may attend to key k of the last q_len positions of the
    sequence (the prefix is always fully visible).  anc_mask is the tree
    allow-mask [bs, q_len, q_len] (row = query node, col = key node).

    This mirrors flashinfer.decode._make_xqa_mtp_causal_mask exactly so the
    chain (lower-triangular) and a tree share the same kernel path.
    """
    bs, q_len, k_len = anc_mask.shape
    if q_len != k_len:
        raise ValueError(f"tree mask must be square, got {tuple(anc_mask.shape)}")
    words = (q_len + 31) // 32
    padded = words * 32
    m = anc_mask.to(torch.bool)
    if padded > q_len:
        m = torch.cat(
            [
                m,
                torch.zeros((bs, q_len, padded - q_len), dtype=torch.bool, device=m.device),
            ],
            dim=-1,
        )
    m = m.view(bs, q_len, words, 32)
    bits = 1 << torch.arange(32, device=m.device, dtype=torch.int64)
    packed = (m.to(torch.int64) * bits).sum(dim=-1).to(torch.uint32)
    return packed.contiguous().view(torch.uint16)


def tree_accept_greedy(
    node_token: torch.Tensor,
    parent: torch.Tensor,
    target_predict: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy acceptance walk on a tree.

    node_token/parent are [bs, budget] (root 0, parent < child).
    target_predict is the target argmax per row of the verify forward
    (row i = prediction after node i).  Returns (accept_len, bonus) where
    accept_len is the number of draft nodes accepted (excluding the root
    anchor) and bonus is the target token at the stopping node.

    Chain acceptance (compute_dflash_correct_drafts_and_bonus) is the special
    case parent[i] == i - 1.
    """
    bs, budget = node_token.shape
    accept_len = torch.zeros(bs, dtype=torch.int32, device=node_token.device)
    bonus = torch.zeros(bs, dtype=torch.int64, device=node_token.device)
    tok = node_token.tolist()
    par = parent.tolist()
    pred = target_predict.tolist()
    for b in range(bs):
        children = {}
        for i, p in enumerate(par[b]):
            if p >= 0:
                children.setdefault(p, []).append(i)
        node = 0
        n = 0
        while True:
            tgt = pred[b][node]
            nxt = None
            for c in children.get(node, ()):
                if tok[b][c] == tgt:
                    nxt = c
                    break
            if nxt is None:
                bonus[b] = tgt
                break
            node = nxt
            n += 1
            if n >= budget - 1:
                bonus[b] = pred[b][node]
                break
        accept_len[b] = n
    return accept_len, bonus
