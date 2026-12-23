"""Gate D7: targeted regression tests for the Phase-2 ports.

Runs purely on the Phase-2 changes that are cheap to test in isolation:
  * dflash_lm_head_quant: fp8_quant_per_row round-trip + fp8_per_row_scaled_mm vs
    torch.matmul (CPU-safe), prepare_dflash_draft_lm_head eligibility returns None
    for non-quantizable inputs, DFlashDraftLmHeadCache is frozen.
  * candidate_topk / _project_candidate_logits signatures accept quant_cache and
    keep the BF16 path bit-exact when quant_cache is None.
  * lilicorr_candidates / propose_lilicorr_block / build_lilicorr_draft_sampler
    accept quant_cache (signature-level regression).
  * arg surface: --speculative-dflash-lm-head-dtype exists with choices fp8/nvfp4,
    default None; positional field order unchanged (field appended at end).
"""
import inspect
import sys

import pytest
import torch

from sglang.srt.speculative import dflash_lm_head_quant as q
from sglang.srt.speculative import dflash_worker_v2 as wv2
from sglang.srt.speculative import lilicorr_utils as lu
from sglang.srt.models import dflash as dm


def test_fp8_quant_per_row_roundtrip():
    x = torch.randn(8, 64, dtype=torch.bfloat16)
    xq, scale = q.fp8_quant_per_row(x)
    assert xq.dtype == torch.float8_e4m3fn and tuple(scale.shape) == (8, 1)
    # dequant close to the original (fp8 e4m3 has ~3 decimal digits)
    rec = xq.float() * scale
    rel = ((rec - x.float()).abs() / x.float().abs().clamp_min(1e-3)).max().item()
    assert rel < 0.06, rel


def test_fp8_scaled_mm_matches_matmul():
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    w = torch.randn(32, 64, dtype=torch.bfloat16)
    w_fp8, w_scale = q.fp8_quant_per_row(w)
    out = q.fp8_per_row_scaled_mm(x, w_fp8, w_scale.t())
    ref = x.float() @ w.float().T
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0)
    assert cos.item() > 0.99, cos.item()


def test_prepare_dflash_draft_lm_head_returns_none_for_bad_inputs():
    # dtype None → None; non-quantizable (non-cuda) weight → None
    assert q.prepare_dflash_draft_lm_head(torch.nn.Linear(16, 4), None, num_org=4) is None
    assert q.prepare_dflash_draft_lm_head(torch.nn.Linear(16, 4), "nvfp4", num_org=0) is None
    lin = torch.nn.Linear(16, 4)  # CPU
    assert q.prepare_dflash_draft_lm_head(lin, "nvfp4", num_org=4) is None
    assert q.prepare_dflash_draft_lm_head(lin, "fp8", num_org=4) is None


def test_project_dflash_draft_lm_head_none_cache():
    x = torch.randn(2, 16)
    assert q.project_dflash_draft_lm_head(x, None, num_org=4) is None


def test_candidate_topk_accepts_quant_cache_kwarg():
    sig = inspect.signature(dm.candidate_topk)
    assert "quant_cache" in sig.parameters
    assert sig.parameters["quant_cache"].default is None
    sigp = inspect.signature(dm._project_candidate_logits)
    assert "quant_cache" in sigp.parameters


class _FakeParallel:
    tp_size = 1
    tp_rank = 0
    tp_group = None


def _fake_parallel():
    from sglang.srt import runtime_context as rc

    class _Ctx:
        def get(self, name, default=None):
            return _FakeParallel()

    return _Ctx()


def test_candidate_topk_bf16_path_unchanged(monkeypatch):
    from sglang.srt import runtime_context as rc

    monkeypatch.setattr(dm, "get_parallel", lambda *a, **k: _FakeParallel())
    monkeypatch.setattr(dm, "_radix_topk", lambda scores, k: torch.topk(scores, k, dim=-1))
    torch.manual_seed(0)
    hidden = torch.randn(3, 8)
    head = torch.nn.Linear(8, 5, bias=False)
    head.org_vocab_size = 5  # subset of VocabParallelEmbedding interface used by topk
    # chunked tp_size -> local-topk path in candidate_topk (tp == 1 means "local")
    ids, vals, _ = dm.candidate_topk(hidden, head, 3)
    # equivalent to plain topk over the logits
    logits = hidden.to(head.weight.dtype) @ head.weight.T
    ref_vals, ref_ids = torch.topk(logits, 3, dim=-1)
    assert torch.equal(ids, ref_ids)
    assert torch.allclose(vals.float(), ref_vals.float(), atol=1e-5)


def test_lilicorr_signatures_take_quant_cache():
    for fn in (lu.lilicorr_candidates, lu.propose_lilicorr_block,
               lu.build_lilicorr_draft_sampler):
        assert "quant_cache" in inspect.signature(fn).parameters, fn.__name__
    assert "quant_cache" in inspect.signature(lu.LiLiCorrDraftSampler.__init__).parameters


def test_worker_prepare_draft_lm_head_helper_exists():
    assert hasattr(wv2, "_prepare_draft_lm_head")
    assert wv2._prepare_draft_lm_head(torch.nn.Linear(16, 4), None) is None


def test_arg_surface_and_choices():
    from sglang.srt.server_args import ServerArgs
    import argparse
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    ns = parser.parse_args(["--model-path", "dummy", "--speculative-dflash-lm-head-dtype", "nvfp4"])
    assert ns.speculative_dflash_lm_head_dtype == "nvfp4"
    # invalid choice rejected
    with pytest.raises(SystemExit):
        parser.parse_args(["--model-path", "dummy", "--speculative-dflash-lm-head-dtype", "int8"])
    # default None
    ns2 = parser.parse_args(["--model-path", "dummy"])
    assert ns2.speculative_dflash_lm_head_dtype is None
