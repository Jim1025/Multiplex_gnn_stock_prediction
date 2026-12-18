"""
input_window_eval.py — 評估議題 3（改版）：輸入視窗長度的結果彙整（第一折）

登記：docs/proposal_1209_revision.md §10 附錄（訓練前寫下）。只做第一折，描述性分析。
run 由 scripts/run_input_window_queue.py 產生（模型不動，只改輸入視窗的天數 T）：

    MAGNET      T = 1 是主結果 tw50_rgcnSA；T = 2–5 是 tw50_rgcnSAT{T}（各 10 顆）
    單市場消融  T = 1 是 tw50_smktSA；T = 2–5 是 tw50_smktSAT{T}（各 10 顆）
    MEIG [1]    T = 1–5 是 tw50_bl_meigT{T}（各 10 顆；相關圖仍用 20 天窗）；主表設定 T = 20 是 tw50_bl_meig（參考）
    LASSO [24]  原文只用前一天（t − 1）的美股報酬，沒有多天的輸入，不變動；只畫 T = 1 的參考線

輸出（判讀規則見登記的第 4 節）：
    每個 arm 的 IC / RankIC（種子平均 ± 種子標準差）
    (a) MAGNET T = 1 − T = l（l = 2–5）的逐日 IC 差、HAC p、四個一起 Holm
    (b) 同一個 T 下 MAGNET − 單市場（T = 1–5）：跨市場增益，五個一起 Holm
    (c) 單市場 T = l − T = 1（l = 2–5）：台股自己較長的歷史有沒有增量，四個一起 Holm
    (d) 每個 l，10 顆種子裡 MAGNET T = l 的 IC 低於同種子 T = 1 的顆數
    (e) 同一個 T 下 MAGNET − LASSO [24]（只作描述）
    MEIG：各 T 的逐日 IC 對 0 的 HAC p，五個一起 Holm
--write：寫 docs/figures/data/eval_input_window.json，供 gen_discussion_figures.py 畫圖。
--t1-rerun：T = 1 的 MAGNET 與單市場改用目前環境重訓的 tw50_rgcnSAT1 / tw50_smktSAT1（登記的備用方案）。

HAC 與資料讀法都用 results_table.py 的（paired_daily、neural_stats、nonneural_stats）。不需要 torch。

用法：
    .venv/bin/python scripts/input_window_eval.py [--write]
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import results_table as R  # noqa: E402

WINDOWS = (1, 2, 3, 4, 5)
LASSO = "*_bipartite_rolling_t2_LASSO"
N_SEEDS = 10
N_DAYS = 246
OUT_JSON = ROOT / "docs" / "figures" / "data" / "eval_input_window.json"


def holm(ps: list[float]) -> list[float]:
    """Holm 校正後的 p（順序與輸入相同）。"""
    order = np.argsort(ps)
    out, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def vs_zero(st: dict, key: str = "ic"):
    """逐日序列對 0 的 HAC 檢定，回傳 (平均, p)。"""
    return R.paired_daily(st, {"daily_" + key: np.zeros_like(st["daily_" + key])}, key)


def summary(st: dict) -> dict:
    return dict(ic=st["ic"], ic_sd=st["ic_sd"], ric=st["ric"], ric_sd=st["ric_sd"], n=st["n"],
                per_ic={s: float(v) for s, v in st["per_ic"].items()})


def tests(name: str, pairs: list[tuple], res: dict, note: str) -> None:
    """pairs = [(標籤, base, other)]；印 base − other 的 IC 差（HAC、Holm）與 RankIC 差。"""
    if not pairs:
        return
    print(f"\n{note}")
    rows = [R.paired_daily(b, o, "ic") for _, b, o in pairs]
    for (lab, b, o), (d, p), ph in zip(pairs, rows, holm([r[1] for r in rows])):
        dr, pr = R.paired_daily(b, o, "ric")
        res["tests"][f"{name}_{lab}"] = dict(ic_diff=d, ic_p=p, ic_p_holm=ph, ric_diff=dr, ric_p=pr)
        print(f"  {lab}: IC {d:+.4f}（p {p:.4f}，Holm {ph:.4f}）   RankIC {dr:+.4f}（p {pr:.4f}）")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help=f"寫 {OUT_JSON.relative_to(ROOT)}")
    ap.add_argument("--t1-rerun", action="store_true", help="T = 1 改用目前環境重訓的 arm（登記的備用方案）")
    ap.add_argument("--allow-partial", action="store_true", help="種子數不足時仍輸出（只供進度檢視，不可 --write）")
    args = ap.parse_args()
    if args.allow_partial and args.write:
        raise SystemExit("--allow-partial 不可與 --write 併用")

    t1 = ("tw50_rgcnSAT1", "tw50_smktSAT1") if args.t1_rerun else ("tw50_rgcnSA", "tw50_smktSA")
    arms = {"MAGNET": {1: t1[0], **{T: f"tw50_rgcnSAT{T}" for T in WINDOWS[1:]}},
            "Single-market": {1: t1[1], **{T: f"tw50_smktSAT{T}" for T in WINDOWS[1:]}},
            "MEIG [1]": {T: f"tw50_bl_meigT{T}" for T in WINDOWS}}
    S: dict = {m: {} for m in arms}
    problems = []
    for m, by_T in arms.items():
        for T, arm in by_T.items():
            st = R.neural_stats(arm)
            if st is None:
                problems.append(f"{arm}: 沒有 run")
                continue
            if st["n"] != N_SEEDS:
                problems.append(f"{arm}: {st['n']} 顆（應為 {N_SEEDS}）")
            if len(st["daily_ic"]) != N_DAYS:
                problems.append(f"{arm}: {len(st['daily_ic'])} 天（應為 {N_DAYS}）")
            S[m][T] = st
    meig20 = R.neural_stats("tw50_bl_meig")
    lasso = R.nonneural_stats(LASSO)
    if problems:
        msg = "run 不完整：\n  " + "\n  ".join(problems)
        if not args.allow_partial:
            raise SystemExit(msg)
        print(msg)

    res = dict(fold=1, n_days=N_DAYS, windows=list(WINDOWS), arms=arms, methods={}, tests={},
               meig_main_T20=summary(meig20), lasso_T1=dict(ic=lasso["ic"], ric=lasso["ric"]))

    print(f"第一折 test，{N_DAYS} 天。IC / RankIC = 種子平均 ± 種子標準差\n")
    print(f"  {'':24s}" + "".join(f"{'T = ' + str(T):>22s}" for T in WINDOWS))
    for m in arms:
        res["methods"][m] = {str(T): summary(S[m][T]) for T in S[m]}
        for key, sd, lab in (("ic", "ic_sd", "IC"), ("ric", "ric_sd", "RankIC")):
            print(f"  {m + ' ' + lab:24s}" + "".join(
                f"{S[m][T][key]:+13.4f} ± {S[m][T][sd]:.4f}" if T in S[m] else f"{'—':>22s}" for T in WINDOWS))
    print(f"  LASSO [24]（只有前一天）  IC {lasso['ic']:+.4f}   RankIC {lasso['ric']:+.4f}")
    print(f"  MEIG [1] 主表設定 T = 20  IC {meig20['ic']:+.4f} ± {meig20['ic_sd']:.4f}   "
          f"RankIC {meig20['ric']:+.4f} ± {meig20['ric_sd']:.4f}（{meig20['n']} 顆）")

    M, G, Sm = S["MAGNET"], S["MEIG [1]"], S["Single-market"]
    longer = [T for T in WINDOWS[1:] if T in M and 1 in M]
    tests("magnet_T1-T", [(f"T{T}", M[1], M[T]) for T in longer], res,
          "(a) MAGNET T = 1 − T = l（逐日 IC，HAC；四個一起 Holm）")
    both = [T for T in WINDOWS if T in M and T in Sm]
    tests("magnet-single", [(f"T{T}", M[T], Sm[T]) for T in both], res,
          "(b) 同一個 T 下 MAGNET − 單市場：跨市場增益（逐日 IC，HAC；五個一起 Holm）")
    s_longer = [T for T in WINDOWS[1:] if T in Sm and 1 in Sm]
    tests("single_T-T1", [(f"T{T}", Sm[T], Sm[1]) for T in s_longer], res,
          "(c) 單市場 T = l − T = 1：台股自己較長的歷史（逐日 IC，HAC；四個一起 Holm）")

    if longer:
        print("\n(d) 同種子比較：MAGNET T = l 的 IC 低於 T = 1 的種子數")
        for T in longer:
            common = sorted(set(M[1]["per_ic"]) & set(M[T]["per_ic"]), key=int)
            lower = sum(M[T]["per_ic"][s] < M[1]["per_ic"][s] for s in common)
            res["tests"][f"magnet_seeds_lower_T{T}"] = dict(lower=int(lower), n=len(common))
            print(f"  T = {T}: {lower} / {len(common)}")

    if M:
        print("\n(e) 同一個 T 下 MAGNET − LASSO [24]（LASSO 只有前一天；只作描述）")
        for T in sorted(M):
            d, p = R.paired_daily(M[T], lasso, "ic")
            dr, pr = R.paired_daily(M[T], lasso, "ric")
            res["tests"][f"magnet-lasso_T{T}"] = dict(ic_diff=d, ic_p=p, ric_diff=dr, ric_p=pr)
            print(f"  T = {T}: IC {d:+.4f}（p {p:.4f}）   RankIC {dr:+.4f}（p {pr:.4f}）")

    if G:
        print("\nMEIG：逐日 IC 對 0（HAC；五個一起 Holm）")
        Ts = sorted(G)
        rows = {T: vs_zero(G[T]) for T in Ts}
        ph = dict(zip(Ts, holm([rows[T][1] for T in Ts])))
        for T in Ts:
            mu, p = rows[T]
            res["tests"][f"meig_T{T}_vs_0"] = dict(mean=mu, p=p, p_holm=ph[T])
            print(f"  T = {T}: IC {mu:+.4f}（p {p:.4f}，Holm {ph[T]:.4f}）")

    if args.write:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
        print(f"\n寫入 {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
