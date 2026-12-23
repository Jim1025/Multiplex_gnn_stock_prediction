"""ADR 項扣掉 h̄₁ 的開關 beta_identity_demean（proposal_1209 §11）。"""

import copy
import json
from pathlib import Path

import pytest
import torch
import yaml

from src.models import build_model

ROOT = Path(__file__).resolve().parents[1]
RUNS = sorted((ROOT / "runs").glob("**/*_tw50_rgcnSA_s42/config_snapshot.yaml"))
pytestmark = pytest.mark.skipif(not RUNS, reason="沒有主結果的 run")


def _model(seed=42, **weak):
    cfg = copy.deepcopy(yaml.safe_load(RUNS[0].read_text()))
    cfg["model"]["weak_links"].update(weak)
    torch.manual_seed(seed)
    return build_model(cfg).eval()


def _h(m, seed=0):
    return torch.randn(4, m.n_l1, 32, generator=torch.Generator().manual_seed(seed))


def test_default_equals_explicit_false():
    a, b = _model(), _model(beta_identity_demean=False)
    assert not a.beta_identity_demean
    assert torch.equal(a._augment_weak(_h(a)), b._augment_weak(_h(b)))


def test_same_parameters_and_initial_values():
    """只換式子：參數名稱、形狀、同一顆種子的初始值都不變。"""
    a, b = _model().state_dict(), _model(beta_identity_demean=True).state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_matches_hand_computation():
    m = _model(beta_identity_demean=True)
    h = _h(m)
    with torch.no_grad():
        m.weak_beta.normal_(0.0, 0.05)
        hbar = h.mean(1)
        B = m._weak_beta_full() * m.weak_mask
        out = m._augment_weak(h)
        for j in range(m.n_l2):
            ref = m.beta_gamma[j] * hbar + torch.einsum("i,bid->bd", B[:, j], h - hbar[:, None])
            if m.has_pair[j]:
                ref = ref + m.beta_alpha[j] * (h[:, m.pair_src[j]] - hbar)
            assert torch.allclose(out[:, j], ref, atol=1e-5)


def test_only_paired_stocks_change():
    a, b = _model(), _model(beta_identity_demean=True)
    d = (a._augment_weak(_h(a)) - b._augment_weak(_h(b))).abs().amax(dim=(0, 2))
    paired = a.has_pair.bool()
    assert int(paired.sum()) == 7
    assert bool((d[~paired] == 0).all()) and bool((d[paired] > 1e-3).all())


def test_is_a_change_of_coordinates():
    """γ′_j = γ_j + α_j（配對股）時，兩種寫法相同。"""
    a, b = _model(), _model(beta_identity_demean=True)
    with torch.no_grad():
        b.beta_gamma += b.beta_alpha * b.has_pair.to(b.beta_alpha.dtype)
    assert torch.allclose(a._augment_weak(_h(a)), b._augment_weak(_h(b)), atol=1e-5)


def test_gradients_reach_alpha_and_gamma():
    m = _model(beta_identity_demean=True)
    m._augment_weak(_h(m)).pow(2).sum().backward()
    paired = m.has_pair.bool()
    assert bool((m.beta_alpha.grad[paired] != 0).all()) and bool((m.beta_alpha.grad[~paired] == 0).all())
    assert bool((m.beta_gamma.grad != 0).all())


def test_requires_identity_term():
    with pytest.raises(ValueError):
        _model(beta_identity_demean=True, beta_use_identity=False)


def test_matched_init_starts_at_the_original_function():
    """對齊起點：同一顆種子下，未訓練的兩個模型耦合輸出相同；只有配對股的 γ 初始值不同。"""
    a, b = _model(), _model(beta_identity_demean=True, beta_demean_matched_init=True)
    assert torch.allclose(a._augment_weak(_h(a)), b._augment_weak(_h(b)), atol=1e-5)
    sa, sb = a.state_dict(), b.state_dict()
    assert [k for k in sa if not torch.equal(sa[k], sb[k])] == ["beta_gamma"]
    changed = sa["beta_gamma"] != sb["beta_gamma"]
    assert torch.equal(changed, a.has_pair.bool())


def test_matched_init_requires_demean():
    with pytest.raises(ValueError):
        _model(beta_demean_matched_init=True)
