"""
method_example_extract.py — 方法章節實例日的真實中間值（SA 種子 42，第一折）

載入主結果 tw50_rgcnSA 種子 42 的 best.pt，對單一天跑一次前向，把三個階段的中間值逐一取出，
寫成 JSON 給 gen_method_example_figures.py 畫圖。

實例日（2026-12-03 起）是 2025-09-16。原本的 2025-04-10 有兩個問題：前一晚的美股輸入裡
SPY、QQQ、AMD 被資料清理用隔天收盤改寫（見 pipeline.py 1c），而且那天 30 檔美股狀態幾乎同向，
三條路徑看不出差別。9/16 不受資料清理影響（同期的事件是 9/10 SNPS → 9/11、9/12，
9/18 INTC → 9/19、9/22）。4/10 仍可用 --date 2025-04-10 重跑。

  Phase 1  原始 / 正規化後的輸入、共用 LSTM 狀態、美股相關係數圖與 GATv2 注意力、台股同產業卷積的
           自身項與鄰居項、型別投影後的 h₁ / h₂
  Phase 2  h̄₁、每檔台股的 α、γ、三條路徑各自的向量與長度、B 最大的幾項、閘門；
           推論時關掉一條路徑（或整個美股側）後當天的 IC（不是重訓）
  Phase 3  ŷ、預測與實際名次、當天 IC / RankIC

只讀 checkpoint 與資料，不改任何既有檔案。eval 模式、torch.no_grad()。

用法：
    .venv/bin/python scripts/method_example_extract.py [--date 2025-09-16] [--out PATH]
    （--out 省略時寫到 docs/figures/data/method_example_<YYYYMMDD>.json）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset.multiplex_dataset import MultiplexDataset, multiplex_collate  # noqa: E402
from src.models import build_model  # noqa: E402
from src.models._universe import universe_from_cfg  # noqa: E402
from src.train.utils import load_checkpoint  # noqa: E402

RUN = ROOT / "runs" / "tw50" / "relational" / "20261023_2142_tw50_rgcnSA_s42"


def norm(v) -> float:
    return float(np.linalg.norm(np.asarray(v, dtype=np.float64)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2025-09-16")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out is None:
        a.out = str(ROOT / "docs" / "figures" / "data" / f"method_example_{a.date.replace('-', '')}.json")

    cfg_path = str(RUN / "config_snapshot.yaml")
    cfg = yaml.safe_load(open(cfg_path))
    torch.manual_seed(42)
    model = build_model(cfg)
    load_checkpoint(RUN / "checkpoints" / "best.pt", model, optimizer=None, map_location=torch.device("cpu"))
    model.eval()
    u = universe_from_cfg(cfg)

    split = None
    for sp in ("test", "val", "train"):
        ds = MultiplexDataset(snapshot_dir=str(ROOT / cfg["data"]["snapshot_dir"]),
                              features_dir=str(ROOT / cfg["data"]["features_dir"]),
                              T=cfg["model"]["lstm"]["T_history"], split=sp, config_path=cfg_path)
        idx = [i for i, f in enumerate(ds.snapshot_files) if a.date in str(f)] or \
              [i for i in range(len(ds)) if ds[i]["target_date"] == a.date]
        if idx:
            split = sp
            break
    assert split is not None, f"找不到 {a.date}"
    item = ds[idx[0]]
    batch = multiplex_collate([item])

    us, tw = list(u.us_nodes), list(u.tw_nodes)
    n1, n2 = len(us), len(tw)
    tw_meta = {d["code"]: d for d in json.load(open(ROOT / "configs" / "universe" / "universe_tw_2019.json"))["tw_nodes"]}

    with torch.no_grad():
        x1 = batch["x_seq_L1"]; x2 = batch["x_seq_L2"]
        lstm = model.lstm
        fi = lstm.feat_idx
        r1 = x1.index_select(-1, fi) if fi is not None else x1
        r2 = x2.index_select(-1, fi) if fi is not None else x2
        z1 = lstm.input_norm(r1); z2 = lstm.input_norm(r2)
        s1 = lstm(x1)[0]; s2 = lstm(x2, layer=1)[0]                         # [n, 64]

        # ② 美股層 GATv2（單層、單頭），取注意力
        ei, ea = batch["edge_index_L1"][0], batch["edge_attr_L1"][0]
        conv = model.gat_L1.convs[0]
        g1, (ei_sl, att) = conv(s1, ei, edge_attr=ea, return_attention_weights=True)
        g1_chk = model.gat_L1(s1, ei, ea)
        assert torch.allclose(g1, g1_chk, atol=1e-5)

        # ③ 台股層同產業卷積：自身項與鄰居項
        g2, msg = model._tw_rgcn(s2.unsqueeze(0))
        g2, msg = g2[0], msg[0]
        own = g2 - msg

        h1 = model.proj_L1(g1); h2 = model.proj_L2(g2)
        # Phase 2
        hbar = h1.mean(0)
        ident = h1.index_select(0, model.pair_src) * model.has_pair.view(-1, 1).to(h1.dtype)
        alpha = model.beta_alpha.detach().view(-1)
        gamma = model.beta_gamma.detach().view(-1)
        Beff = (model._weak_beta_full() * model.weak_mask).detach()                 # [n1, n2]
        t1 = ident * alpha.view(-1, 1)
        t2 = gamma.view(-1, 1) * hbar.view(1, -1)
        t3 = torch.einsum("ij,id->jd", Beff, h1 - hbar)
        hhat = t1 + t2 + t3
        hhat_chk = model._augment_weak(h1.unsqueeze(0))[0]
        assert torch.allclose(hhat, hhat_chk, atol=1e-5)
        hf, _, gate = model.fusion(hhat.unsqueeze(0), h2.unsqueeze(0))
        hf, gate = hf[0], gate[0]
        yhat = model.head(hf.unsqueeze(0))[0]
        yhat_full, ex = model(batch)
        assert torch.allclose(yhat, yhat_full[0], atol=1e-5)

        # 推論時關掉一條路徑（或整個美股側）：同一個訓練好的模型、同一天，只把那一項設成 0
        def yhat_with(h: torch.Tensor) -> np.ndarray:
            hf_, _, _ = model.fusion(h.unsqueeze(0), h2.unsqueeze(0))
            return model.head(hf_)[0].numpy()
        switch_yhat = {"no_identity": yhat_with(hhat - t1), "no_factor": yhat_with(hhat - t2),
                       "no_residual": yhat_with(hhat - t3), "no_us": yhat_with(torch.zeros_like(hhat))}

    y = batch["y"][0].numpy() if "y" in batch else item["y"].numpy()
    yh = yhat.numpy()
    ic = float(np.corrcoef(yh, y)[0, 1]); ric = float(stats.spearmanr(yh, y).correlation)
    switch_ic = {k: float(np.corrcoef(v, y)[0, 1]) for k, v in switch_yhat.items()}
    pred_rank = (-yh).argsort().argsort() + 1
    true_rank = (-y).argsort().argsort() + 1

    # 美股圖
    src, dst = ei.numpy()
    w = ea.numpy().reshape(-1)
    att = att.numpy().reshape(-1); s_, d_ = ei_sl.numpy()

    # 台股產業鄰居
    ind = [u.industry[c] for c in tw]
    M = model.tw_rel_M[0].numpy()

    # 沿 h̄₁ 方向的分量與垂直分量（這一天 30 檔 h₁ 幾乎同向，① ② 都落在 h̄₁ 上）
    e = (hbar / hbar.norm()).numpy()

    def split_par(v) -> tuple[float, float]:
        v = np.asarray(v, dtype=np.float64)
        p = float(v @ e)
        return p, float(np.linalg.norm(v - p * e))

    # 收漲停：當天收盤 = 最高價、且漲幅 >= 9%（原始價格檔，只用來標示並列，不進模型）
    def limit_up(code: str) -> bool:
        df = pd.read_csv(ROOT / "data" / "raw" / "tw" / f"{code}.csv", index_col=0, parse_dates=True)
        k = df.index.get_loc(pd.Timestamp(a.date))
        c0, c1, h = df["Close"].iloc[k - 1], df["Close"].iloc[k], df["High"].iloc[k]
        return bool(c1 / c0 - 1 >= 0.09 and abs(c1 - h) < 1e-6)

    def tw_row(j: int) -> dict:
        code = tw[j]
        p = int(model.pair_src[j]) if bool(model.has_pair[j]) else -1
        b = Beff[:, j].numpy()
        top = np.argsort(-np.abs(b))[:5]
        return dict(
            code=code, name=tw_meta[code]["name"], industry=ind[j],
            adr=us[p] if p >= 0 else None,
            x_raw=float(r2[0, -1, j, 0]), x_norm=float(z2[0, -1, j, 0]),
            s_norm=norm(s2[j]), own_norm=norm(own[j]), msg_norm=norm(msg[j]), g_norm=norm(g2[j]),
            n_ind_nbrs=int((M[j] > 0).sum()), ind_nbrs=[tw[k] for k in np.where(M[j] > 0)[0]],
            h2_norm=norm(h2[j]),
            alpha=float(alpha[j]), gamma=float(gamma[j]),
            t1_norm=norm(t1[j]), t2_norm=norm(t2[j]), t3_norm=norm(t3[j]), hhat_norm=norm(hhat[j]),
            cos_t1_t2=float(torch.nn.functional.cosine_similarity(t1[j], t2[j], dim=0)) if p >= 0 else None,
            B_top=[dict(us=us[i], b=float(b[i])) for i in top],
            gate_mean=float(gate[j].mean()), gate=gate[j].numpy().tolist(),
            hf_norm=norm(hf[j]),
            par={k: split_par(v[j]) for k, v in (("t1", t1), ("t2", t2), ("t3", t3), ("hhat", hhat))},
            limit_up=limit_up(code),
            yhat=float(yh[j]), y=float(y[j]), pred_rank=int(pred_rank[j]), true_rank=int(true_rank[j]),
        )

    out = dict(
        date=a.date, split=split, run=str(RUN.relative_to(ROOT)),
        us=[dict(ticker=us[i], x_raw=float(r1[0, -1, i, 0]), x_norm=float(z1[0, -1, i, 0]),
                 s_norm=norm(s1[i]), g_norm=norm(g1[i]), h1_norm=norm(h1[i]),
                 in_deg=int((dst == i).sum()), industry=u.industry.get(us[i]),
                 cos_hbar=float(torch.nn.functional.cosine_similarity(h1[i], hbar, dim=0)))
            for i in range(n1)],
        us_edges=[dict(src=int(a_), dst=int(b_), w=float(c_)) for a_, b_, c_ in zip(src, dst, w)],
        us_att=[dict(src=int(a_), dst=int(b_), att=float(c_)) for a_, b_, c_ in zip(s_, d_, att)],
        tw=[tw_row(j) for j in range(n2)],
        hbar_norm=norm(hbar),
        h1=h1.numpy().tolist(), h2=h2.numpy().tolist(), hhat=hhat.numpy().tolist(),
        ic=ic, rank_ic=ric, switch_ic=switch_ic, sd_ratio=float(yh.std() / y.std()),
        mean_yhat=float(yh.mean()), mean_y=float(y.mean()),
        gate_mean_all=float(gate.mean()),
        gate_mean_paired=float(gate[model.has_pair.bool()].mean()),
        gate_mean_unpaired=float(gate[~model.has_pair.bool()].mean()),
    )
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"{a.date}（{split}）IC {ic:.4f}  RankIC {ric:.4f}  美股邊 {len(src)}  h̄₁ {out['hbar_norm']:.2f}")
    print(f"閘門平均 {out['gate_mean_all']:.3f}（配對 {out['gate_mean_paired']:.3f}、未配對 {out['gate_mean_unpaired']:.3f}）")
    print("推論時關掉一條路徑的當天 IC：" + "  ".join(f"{k} {v:+.4f}" for k, v in switch_ic.items()))
    print(f"美股 30 檔 cos(h1, h̄1) 最小 {min(r['cos_hbar'] for r in out['us']):.3f}；"
          f"收漲停 {sum(r['limit_up'] for r in out['tw'])} 檔")
    for t in ("TSM", "NVDA", "SMH"):
        r = out["us"][us.index(t)]
        print(f"  {t}: x {r['x_raw']:+.4f}  z {r['x_norm']:+.2f}  |s| {r['s_norm']:.2f}  入度 {r['in_deg']}  |h1| {r['h1_norm']:.2f}")
    print(f"  美股 30 檔平均 x {np.mean([r['x_raw'] for r in out['us']]):+.4f}")
    for c in ("2330", "2454", "2882", "2412"):
        r = out["tw"][tw.index(c)]
        print(f"  {c} {r['name']}: x {r['x_raw']:+.4f}  鄰居 {r['n_ind_nbrs']}  α {r['alpha']:.2f}  γ {r['gamma']:+.2f}  "
              f"①{r['t1_norm']:.2f} ②{r['t2_norm']:.2f} ③{r['t3_norm']:.2f} ĥ {r['hhat_norm']:.2f}  g {r['gate_mean']:.2f}  "
              f"ŷ {r['yhat']:+.3f} ({r['pred_rank']})  y {r['y']:+.3f} ({r['true_rank']})  "
              f"B {[(b['us'], round(b['b'], 2)) for b in r['B_top'][:3]]}")


if __name__ == "__main__":
    main()
