"""
topk_trading_eval.py — 第四項評估：Top-k 多空交易模擬（第一折，不重訓）

每天依 ŷ 做多前 k 檔、放空後 k 檔（等權、金額中性），k ∈ {1, 3, 5, 10, 15, 20, 25}。兩種報酬：
    收盤到收盤 r_tot（模型的預測目標；訊號在台股收盤後才存在，時序上不可執行）
    開盤到收盤 r_int（開盤進場、收盤平倉，可執行）
指標：年化 Sharpe（毛、無成本），神經方法逐種子算再平均；年化報酬；打平成本（每邊 bp）。

方法：MAGNET（tw50_rgcnSA）、單市場（tw50_smktSA）、MEIG [1]（tw50_bl_meig，10 顆）、LASSO [24]（主表同一個檔）。

用法：
    .venv/bin/python scripts/topk_trading_eval.py [--write]
--write：寫 docs/figures/data/eval_topk_trading.json，供 gen_discussion_figures.py 畫圖。
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from overnight_decomposition import find_seeds, tw_panel  # noqa: E402

KS = (1, 3, 5, 10, 15, 20, 25)
ANN = np.sqrt(252.0)
MEIG_SEEDS = {"7", "42", "123", "11", "99", "314", "555", "777", "888", "2026"}
OUT_JSON = ROOT / "docs" / "figures" / "data" / "eval_topk_trading.json"


def runs() -> dict[str, list[Path]]:
    meig = [d for d in find_seeds("tw50_bl_meig") if d.rsplit("_s", 1)[1] in MEIG_SEEDS]
    lasso = sorted(glob.glob(str(ROOT / "runs" / "**" / "*_bipartite_rolling_t2_LASSO"), recursive=True))[-1:]
    return {"MAGNET": find_seeds("tw50_rgcnSA"), "MAGNET-single market": find_seeds("tw50_smktSA"),
            "Bipartite-LASSO [24]": lasso, "MEIG [1]": meig}


def daily_ls(pred: pd.DataFrame, k: int, col: str) -> np.ndarray:
    out = []
    for _, g in pred.groupby("target_date", sort=True):
        g = g.sort_values("y_hat", kind="mergesort")
        out.append(g[col].values[-k:].mean() - g[col].values[:k].mean())
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    R = runs()
    for m, ds in R.items():
        want = 1 if "LASSO" in m else 10
        if len(ds) != want:
            raise SystemExit(f"{m}: {len(ds)} 個 run（應為 {want}）")
    ref = pd.read_csv(Path(R["MAGNET"][0]) / "predictions" / "test_predictions.csv", dtype={"ticker": str})
    px = tw_panel(sorted(ref.ticker.unique()))
    px["target_date"] = px.target_date.dt.strftime("%Y-%m-%d")

    res = dict(fold=1, ks=list(KS), methods={})
    for m, ds in R.items():
        per = {c: {k: [] for k in KS} for c in ("r_tot", "r_int")}
        for d in ds:
            p = pd.read_csv(Path(d) / "predictions" / "test_predictions.csv", dtype={"ticker": str})
            p = p.merge(px, on=["target_date", "ticker"], how="left")
            bad = int((np.abs(p.y - p.r_tot) > 1e-6).sum()) + int(p.r_int.isna().sum())
            if bad or p.target_date.nunique() != 246:
                raise SystemExit(f"對齊閘門未通過：{d}（{bad} 筆、{p.target_date.nunique()} 天）")
            for c in per:
                for k in KS:
                    per[c][k].append(daily_ls(p, k, c))
        res["methods"][m] = {}
        for c in per:
            rows = {}
            for k in KS:
                sh = [r.mean() / r.std(ddof=1) * ANN for r in per[c][k]]
                mu = [r.mean() for r in per[c][k]]
                rows[str(k)] = dict(sharpe=float(np.mean(sh)), sharpe_sd=float(np.std(sh, ddof=1)) if len(sh) > 1 else None,
                                    ann_ret=float(np.mean(mu) * 252), breakeven_bp_per_side=float(np.mean(mu) / 2 * 1e4))
            res["methods"][m][c] = rows

    for c, lab in (("r_int", "開盤到收盤（可執行）"), ("r_tot", "收盤到收盤（不可執行）")):
        print(f"\n年化 Sharpe，{lab}，毛、無成本")
        print(f"  {'':24s}" + "".join(f"{'k=' + str(k):>14s}" for k in KS))
        for m in R:
            print(f"  {m:24s}" + "".join(
                f"{res['methods'][m][c][str(k)]['sharpe']:+8.2f}" + (f"±{res['methods'][m][c][str(k)]['sharpe_sd']:.2f}"
                if res['methods'][m][c][str(k)]['sharpe_sd'] is not None else "     ") for k in KS))
        print("  年化報酬 / 打平成本（bp／邊）k=5：" + "；".join(
            f"{m} {res['methods'][m][c]['5']['ann_ret']:+.1%} / {res['methods'][m][c]['5']['breakeven_bp_per_side']:.1f}" for m in R))
    if args.write:
        OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
        print(f"\n寫入 {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
