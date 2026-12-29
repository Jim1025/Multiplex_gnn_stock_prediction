"""
adr_demean_explain.py — ② 扣掉 h̄₁ 為什麼沒有可偵測的差異、名目上又略低（proposal_1209 §11.7，事後檢查）

只用 §11 已存的 best.pt 與預測檔，不訓練。編號依簡報：① γⱼ·h̄₁、② ADR 項、③ 殘差項。
    1 交換預測：同種子把配對 7 檔或未配對 43 檔換成 P（或 M）的預測，看 IC 差從哪一群來
    2 關掉 ②：訓練好的模型把 ② 設為 0；兩版對等的比較是只關掉 αⱼ·(h₁,p(j) − h̄₁)（adr_dev_removed）
    3 大盤總權重掃描：配對股的 h̄₁ 總權重加上 δ，其餘不動
    4 h̄₁ 的能量裡，跨日不變的比例（常數取自 train）
    5 第 0 步：美股編碼器收到的梯度，P 相對原式的比（M 的第 0 步與原式是同一個函數，不必算）
    6 逐種子的差

用法：.venv/bin/python scripts/adr_demean_explain.py [--write] [--workers 6]
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import results_table as R  # noqa: E402
import stock_linkage_eval as L  # noqa: E402

ARMS = {"main": "tw50_rgcnSA", "P": "tw50_rgcnSAadrdmP", "M": "tw50_rgcnSAadrdmM"}
DELTAS = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
OUT_JSON = ROOT / "docs" / "figures" / "data" / "eval_adr_demean_explain.json"


def ic_parts(H: np.ndarray, Y: np.ndarray, pair: np.ndarray) -> dict:
    """[天, 檔] -> 全部、配對 7 檔、未配對 43 檔的 IC（分組為每檔平均貢獻，與 §6 相同）。"""
    ok = (np.ptp(H, 1) > 0) & (np.ptp(Y, 1) > 0)
    z = lambda a: (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True)
    S = z(H[ok].astype(float)) * z(Y[ok].astype(float))
    return dict(all=float(S.mean()), paired=float(S[:, pair].mean()), unpaired=float(S[:, ~pair].mean()))


def probe(job: tuple[str, str, str]) -> tuple[str, str, dict]:
    """單一 run 的檢查 2–4：每個 split 只跑一次 Phase 1，之後只重算 ĥ₁ 與後段。"""
    arm, seed, d = job
    import torch
    import coupling_geometry as CG
    sys.stdout = open("/dev/null", "w")             # MultiplexDataset 每次都印一行
    torch.set_num_threads(1)
    m, cfg, p = CG.make_model(Path(d))
    pair, out, c = m.has_pair.bool(), {}, None
    pw = m.has_pair.view(1, -1, 1).float()
    for sp in ("train", "val", "test"):
        h1, h2, y, yh = [], [], [], []
        with torch.no_grad():
            for b in CG.make_loader(cfg, p, sp):
                pred, ex = m(b)
                h1.append(ex["h_L1"]); h2.append(ex["h_L2"]); yh.append(pred); y.append(b["y"])
            h1, h2, yh, y = (torch.cat(v) for v in (h1, h2, yh, y))
            hbar = h1.mean(1, keepdim=True)
            if sp == "train":
                c = hbar.mean(0, keepdim=True)
                continue
            run = lambda h: m.head(m.fusion(h, h2)[0])
            hat = m._augment_weak(h1)
            assert torch.allclose(run(hat), yh, atol=1e-6)
            ident = h1.index_select(1, m.pair_src) * pw
            if m.beta_identity_demean:
                ident = ident - hbar * pw
            t2 = ident * m.beta_alpha.view(1, -1, 1)
            Y, P = y.numpy(), pair.numpy()
            f = lambda h: ic_parts(run(h).numpy(), Y, P)
            r = dict(base=f(hat), no_adr=f(hat - t2), sweep={str(k): f(hat + k * hbar * pw) for k in DELTAS})
            dev = (h1.index_select(1, m.pair_src) - hbar) * pw * m.beta_alpha.view(1, -1, 1)
            r["adr_dev_removed"] = f(hat - dev)
            if not m.beta_identity_demean:          # 原式 ② 裡的 αⱼ·h̄₁：凍結成 train 的常數，只拿掉隨日變動的部分
                r["adr_common_frozen"] = f(hat + (c - hbar) * pw * m.beta_alpha.view(1, -1, 1))
                r["adr_common_removed"] = f(hat - hbar * pw * m.beta_alpha.view(1, -1, 1))
            r["common_const_share"] = float(c.pow(2).sum() / hbar.pow(2).sum(-1).mean())
            r["common_over_dev"] = float(hbar.norm(dim=-1).mean() / (h1 - hbar).norm(dim=-1).mean())
            r["adr_norm"] = float(t2[:, pair].norm(dim=-1).mean())
            out[sp] = r
    return arm, seed, out


def step0(job: tuple[str, str, str]) -> tuple[str, str, dict]:
    """檢查 5：訓練第 0 步（尚未更新）在 train 各批次的梯度大小，三個版本用同樣的初始值、批次與 dropout。"""
    arm, seed, d = job
    import torch
    import yaml
    import coupling_geometry as CG
    from src.models import build_model
    from src.train.utils import set_seed
    sys.stdout = open("/dev/null", "w")
    torch.set_num_threads(1)
    cfg, p = CG.load_cfg(Path(d))
    set_seed(int(seed))
    m = build_model(cfg).train()
    groups = {"us_encoder": ("gat_L1", "proj_L1"), "shared_lstm": ("lstm",), "gate": ("fusion",), "head": ("head",)}
    acc = {k: [] for k in groups}
    for i, b in enumerate(CG.make_loader(cfg, p, "train")):
        torch.manual_seed(i)
        m.zero_grad()
        y, ex = m(b)
        m.compute_loss(y, b["y"], ex)[0].backward()
        for k, pre in groups.items():
            acc[k].append(float(torch.sqrt(sum(q.grad.pow(2).sum() for n, q in m.named_parameters()
                                               if q.grad is not None and n.startswith(pre)))))
    return arm, seed, {k: float(np.mean(v)) for k, v in acc.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    runs = {k: R.find_seeds(t) for k, t in ARMS.items()}
    seeds = sorted(runs["main"], key=int)
    jobs = [(k, s, runs[k][s]) for s in seeds for k in ARMS]
    with ProcessPoolExecutor(a.workers) as ex:
        fp, fg = [ex.submit(probe, j) for j in jobs], [ex.submit(step0, j) for j in jobs if j[0] != "M"]
        pr, gr = {(k, s): r for k, s, r in (f.result() for f in fp)}, {(k, s): r for k, s, r in (f.result() for f in fg)}

    # 1 交換預測、6 逐種子
    paired = L.build_groups()["ADR-paired"]
    pred = {}
    for k in ARMS:
        for s in seeds:
            df = pd.read_csv(R._pred_file(runs[k][s]), dtype={"ticker": str})
            H, Y = (df.pivot(index="target_date", columns="ticker", values=v).sort_index() for v in ("y_hat", "y"))
            pred[k, s] = H.to_numpy(float)
    mask, Y = np.array([t in paired for t in H.columns]), Y.to_numpy(float)
    res = dict(swap={}, seeds={}, probe={}, step0={})
    for k in ("P", "M"):
        rows = []
        for s in seeds:
            A, B = pred["main", s], pred[k, s]
            base = ic_parts(A, Y, mask)["all"]
            rows.append([ic_parts(np.where(mask, B, A), Y, mask)["all"] - base,
                         ic_parts(np.where(mask, A, B), Y, mask)["all"] - base,
                         ic_parts(B, Y, mask)["all"] - base])
        X = np.array(rows)
        res["swap"][k] = dict(only_paired=X[:, 0].tolist(), only_unpaired=X[:, 1].tolist(), all=X[:, 2].tolist())
        d = X[:, 2]
        drop2 = np.sort(d)[2:]
        res["seeds"][k] = dict(zip(seeds, d.tolist())) | dict(median=float(np.median(d)), mean=float(d.mean()),
                                                             mean_without_two_lowest=float(drop2.mean()))
        print(f"{k} − 原式：只換配對 7 檔 {X[:, 0].mean():+.4f}（{(X[:, 0] < 0).sum()}/10 顆下降）、只換未配對 43 檔 "
              f"{X[:, 1].mean():+.4f}（{(X[:, 1] < 0).sum()}/10）、全換 {d.mean():+.4f}；中位數 {np.median(d):+.4f}、"
              f"去掉最低兩顆 {drop2.mean():+.4f}；逐種子 " + " ".join(f"{s}:{v:+.4f}" for s, v in zip(seeds, d)))
    base = np.array([ic_parts(pred["main", s], Y, mask)["all"] for s in seeds])
    iu = np.triu_indices(len(seeds), 1)
    res["seeds"]["main_pairwise_abs_diff"] = float(np.abs(base[:, None] - base[None])[iu].mean())
    for k in ("P", "M"):
        res["seeds"][k]["abs_diff"] = float(np.abs(res["swap"][k]["all"]).mean())
    print(f"同式不同種子的 |IC 差| 平均 {res['seeds']['main_pairwise_abs_diff']:.4f}；同種子 |P−原式| {res['seeds']['P']['abs_diff']:.4f}、"
          f"|M−原式| {res['seeds']['M']['abs_diff']:.4f}")

    # 2–4
    for sp in ("val", "test"):
        print(f"\n[{sp}] IC：全部 / 配對 7 / 未配對 43（10 顆平均）")
        for k in ARMS:
            g = lambda path: {q: float(np.mean([reduce(lambda o, x: o[x], path, pr[k, s][sp])[q]
                                                for s in seeds])) for q in ("all", "paired", "unpaired")}
            row = {"base": g(["base"]), "no_adr": g(["no_adr"]), "adr_dev_removed": g(["adr_dev_removed"])} | {f"d{x:+g}": g(["sweep", str(x)]) for x in DELTAS}
            if k == "main":
                row |= {q: g([q]) for q in ("adr_common_frozen", "adr_common_removed")}
            row |= {q: float(np.mean([pr[k, s][sp][q] for s in seeds])) for q in ("common_const_share", "common_over_dev", "adr_norm")}
            res["probe"][f"{sp}_{k}"] = row
            for n, v in row.items():
                print(f"  {k:5s}{n:20s}" + ("" .join(f"{v[q]:+9.4f}" for q in v) if isinstance(v, dict) else f"{v:9.3f}"))

    # 5
    print("\n第 0 步梯度大小，相對原式的比（10 顆的中位數，括號為範圍）")
    for k in ("P",):
        res["step0"][k] = {}
        for q in gr["main", seeds[0]]:
            x = np.array([gr[k, s][q] / gr["main", s][q] for s in seeds])
            res["step0"][k][q] = dict(median=float(np.median(x)), per_seed=x.tolist())
            print(f"  {k}  {q:12s} {np.median(x):.3f}（{x.min():.3f} ~ {x.max():.3f}）")
    if a.write:
        OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
        print(f"寫入 {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
