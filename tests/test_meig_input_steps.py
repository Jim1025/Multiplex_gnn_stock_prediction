"""
test_meig_input_steps.py — MEIG [1] 的輸入視窗長度（model.meig.input_steps）的回歸與隔離檢查

評估議題 3 改成「輸入視窗長度」（proposal_1209 §10）。MEIG 的相關圖是在輸入窗內現算的（主表 run 的 T_history = 20），
窗縮到 1 天就算不出相關係數。所以 input_steps = k 的定義是：相關圖仍用整個 20 天窗估計，只把最後 k 天交給 GCN 與 LSTM。
這裡驗證：

  1. 預設值不變：用改過的程式重評主表 MEIG s42 的 best.pt（CPU），與存下的 CPU 重評預測逐筆相同（≤ 1e-6）
  2. input_steps = T 與不設逐位元相同
  3. input_steps = k 等於手算的參考：圖用整個窗、GCN / CGAT / LSTM / head 只吃最後 k 天
  4. 圖不受 k 影響：改動最後 k 天以外的輸入會改變輸出（經由圖），而 k 天內外的輸入都在整窗的相關係數裡
  5. input_steps 不改參數：同一個種子初始化，state_dict 的鍵、形狀與數值都相同
  6. 不合法的值拋錯（0、非整數、大於 T；train.py 的旗標用在非 MEIG 的設定）

用本機的 MEIG s42 run 與 tw50 快照（runs/、data/ 不進版控）；沒有就略過。

    .venv/bin/python -m pytest tests/test_meig_input_steps.py -v
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset.multiplex_dataset import MultiplexDataset, multiplex_collate  # noqa: E402
from src.models import build_model  # noqa: E402
from src.train.utils import load_checkpoint  # noqa: E402

MEIG = ROOT / "runs" / "tw50" / "baselines" / "20260814_1549_tw50_bl_meig_s42"
CFG_PATH = MEIG / "config_snapshot.yaml"
SA_CFG = ROOT / "runs" / "tw50" / "relational" / "20261023_2142_tw50_rgcnSA_s42" / "config_snapshot.yaml"

pytestmark = pytest.mark.skipif(not (MEIG / "checkpoints" / "best.pt").exists(), reason="沒有本機的 MEIG s42 run")


def _cfg(**meig_kw) -> dict:
    cfg = yaml.safe_load(open(CFG_PATH))
    cfg["model"].setdefault("meig", {}).update(meig_kw)
    return cfg


def _model(seed: int = 0, **meig_kw):
    torch.manual_seed(seed)
    m = build_model(_cfg(**meig_kw))
    m.eval()
    return m


@pytest.fixture(scope="module")
def test_ds() -> MultiplexDataset:
    cfg = _cfg()
    return MultiplexDataset(snapshot_dir=str(ROOT / cfg["data"]["snapshot_dir"]),
                            features_dir=str(ROOT / cfg["data"]["features_dir"]),
                            T=cfg["model"]["lstm"]["T_history"], split="test", config_path=str(CFG_PATH))


@pytest.fixture(scope="module")
def batch(test_ds) -> dict:
    return multiplex_collate([test_ds[i] for i in (0, 1, 100, 245)])


def _reference(m, batch: dict, k: int) -> torch.Tensor:
    """手算：相關圖用整個窗，GCN / CGAT / LSTM / head 只吃最後 k 天（不經過 m.forward）。"""
    x_all = torch.cat([batch["x_seq_L1"], batch["x_seq_L2"]], dim=2)
    B, T, n_all, _ = x_all.shape
    n1 = batch["x_seq_L1"].size(2)
    if m._masks_built_for != (n1, n_all - n1):
        m._build_block_masks(n1, n_all - n1, x_all.device)
    r = x_all[..., m.CORR_FEATURE_IDX]
    r = (r - r.mean(dim=1, keepdim=True)) / (r.std(dim=1, keepdim=True, unbiased=False) + 1e-8)
    corr = torch.einsum("btu,btv->buv", r, r) / T
    A = [m._normalize_adj((corr > th) & mk) for th, mk in
         ((m.theta_intra, m.intra1_mask), (m.theta_intra, m.intra2_mask), (m.theta_inter, m.inter_mask))]
    xk = x_all[:, -k:]
    Z = [m._gcn_branch(br, a, xk) for br, a in zip((m.gcn_intra_L1, m.gcn_intra_L2, m.gcn_inter), A)]
    w = torch.softmax(m.cgat_w, dim=0)
    Zm = w[0] * Z[0] + w[1] * Z[1] + w[2] * Z[2]
    h_seq, _ = m.lstm(Zm.permute(0, 2, 1, 3).reshape(B * n_all, k, -1))
    h = h_seq[:, -1, :].reshape(B, n_all, -1)
    return m.predictor(h[:, n1:, :])


def test_default_reproduces_meig_checkpoint(test_ds):
    model = build_model(_cfg())
    load_checkpoint(MEIG / "checkpoints" / "best.pt", model, optimizer=None, map_location="cpu")
    model.eval()
    assert model.input_steps is None
    bs = int(_cfg()["training"]["batch_size"])
    rows = []
    with torch.no_grad():
        for i in range(0, len(test_ds), bs):
            y_hat, _ = model(multiplex_collate([test_ds[j] for j in range(i, min(i + bs, len(test_ds)))]))
            rows.append(y_hat.numpy())
    pred = np.vstack(rows)
    df = pd.read_csv(MEIG / "predictions" / "test_predictions_reeval.csv", dtype={"ticker": str})
    H = df.pivot(index="target_date", columns="ticker", values="y_hat").sort_index()
    H = H[[str(t) for t in test_ds.tw_codes]]
    assert pred.shape == H.shape == (246, 50)
    np.testing.assert_allclose(pred, H.to_numpy(), atol=1e-6, rtol=0)


def test_full_window_equals_default(batch):
    T = batch["x_seq_L1"].size(1)
    a, b = _model(seed=3), _model(seed=3, input_steps=T)
    with torch.no_grad():
        ya, _ = a(batch)
        yb, _ = b(batch)
    assert torch.equal(ya, yb)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_matches_reference(batch, k):
    m = _model(seed=5, input_steps=k)
    with torch.no_grad():
        y, ex = m(batch)
        ref = _reference(m, batch, k)
    assert y.shape == (4, 50)
    torch.testing.assert_close(y, ref, atol=1e-6, rtol=0)
    # 圖的密度與預設（整窗）相同：圖不跟著 k 變
    d0 = _model(seed=5)(batch)[1]["inter_edge_density"]
    assert torch.equal(ex["inter_edge_density"], d0)


def test_graph_uses_full_window(batch):
    """k = 3 時，改動前 17 天只會經由相關圖影響輸出：把前 17 天換成雜訊，邊與輸出都會改變。"""
    m = _model(seed=9, input_steps=3)
    b2 = copy.copy(batch)
    for key in ("x_seq_L1", "x_seq_L2"):
        x = batch[key].clone()
        g = torch.Generator().manual_seed(11)
        x[:, :-3] = torch.randn(x[:, :-3].shape, generator=g) * x.std()
        b2[key] = x
    with torch.no_grad():
        y0, e0 = m(batch)
        y1, e1 = m(b2)
    assert not torch.equal(e0["inter_edge_density"], e1["inter_edge_density"])
    assert not torch.allclose(y0, y1)


def test_same_parameters():
    a, b = _model(seed=7), _model(seed=7, input_steps=3)
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb)
    for key in sa:
        assert sa[key].shape == sb[key].shape and torch.equal(sa[key], sb[key]), key


def test_invalid_values(batch):
    for bad in (0, -1, 2.5):
        with pytest.raises(ValueError, match="input_steps"):
            build_model(_cfg(input_steps=bad))
    m = _model(input_steps=21)
    with pytest.raises(ValueError, match="大於輸入窗"):
        m(batch)


def test_train_flag_rejects_non_meig():
    from src.train.train import train
    with pytest.raises(ValueError, match="architecture = meig"):
        train(config_path=str(SA_CFG), meig_input_steps=3, tag="should_not_run")
    with pytest.raises(ValueError, match="T_history"):
        train(config_path=str(CFG_PATH), meig_input_steps=21, tag="should_not_run")
