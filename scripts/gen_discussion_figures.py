"""
gen_discussion_figures.py — 評估章節的圖（英文，2:1）

2026-11-23 依教授意見重新規劃：每個議題對應 MAGNET 與 [1]、[24] 的一項設計差異，橫軸是一個變因，
四個方法（實驗組 MAGNET、MAGNET 單市場；對照組 [24] Bipartite、[1] MEIG）在每張圖都出現，
顏色與標記全章固定。

    eval_plan_overall.svg          議題 1 整體比較：變因 = 測試期（第一折 2025、第二折 2024），
                                   [24] 列出全部 8 個學習器；取代原本的結果表 + 累積 IC 圖
    eval_plan_info_source.svg      議題 2 資訊來源：變因 = 只用台股 / 只用美股 / 台股 + 美股
    eval_plan_info_lag.svg         議題 3 資訊時效：變因 = 美股輸入落後 1–4 天
    eval_plan_info_timing.svg      議題 3 的簡報版（2026-11-26）：(a) 同上；(b) 次日報酬切成隔夜跳空與盤中，
                                   同一組預測對兩段的 IC（docs/figures/data/eval_check_overnight.json，proposal_1209 §9.4）
    eval_plan_market_state.svg     議題 4 市場狀態：變因 = 美股前一晚等權報酬絕對值的五分位
    eval_plan_market_state_signed.svg （備用頁）議題 4 的延伸：變因 = 帶正負號的美股前一晚漲跌五分位
                                   （docs/figures/data/eval_market_state_signed.json，proposal_1209 §5）
    eval_plan_stock_linkage.svg    議題 5 個股與美股的對應：變因 = 台股的分組（ADR 配對 7、未配對 43，虛線後是未配對依產業
                                   拆成電子 / 金融 / 傳產），縱軸是逐檔 IC 貢獻的組內平均（proposal_1209 §6）
    eval_plan_ablation.svg         （備用頁）其他元件的消融，只拿掉誤差棒
    eval_plan_cum_ic.svg           （已不用）累積 IC，未改

全部是真實數據，沒有假設值：
    整體比較             由預測檔重算，算法與 scripts/results_table.py 相同（第一折 neural_stats /
                         nonneural_stats / paired_daily；第二折照 _fold2_rows 的規則），執行時印出數字供對照主表
    資訊來源、資訊時效   docs/figures/data/eval_bipartite_variants.json（scripts/bipartite_variants_eval.py --write）
    資訊時效的 MAGNET        docs/figures/data/eval_input_lag.json（scripts/input_lag_eval.py --write，proposal_1209 §2）
    資訊來源、資訊時效的 MEIG  docs/figures/data/eval_meig_10seeds.json（scripts/meig_seeds_eval.py --write，proposal_1209 §8）
    市場狀態             docs/figures/data/eval_market_state.json（scripts/market_state_eval.py --write）
    個股與美股的對應     docs/figures/data/eval_stock_linkage.json（scripts/stock_linkage_eval.py --write）
    消融                 docs/results_table.md 與 proposal_819 §83

    .venv/bin/python scripts/gen_discussion_figures.py [--fmt svg|png] [--out DIR]
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "svg.fonttype": "none"})

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "figures" / "data"
LASSO = "Bipartite-LASSO [24]"
# 每個方法固定一種顏色與一種標記，全章四張圖一致；圖例也固定照這個順序
STYLE = {
    "MAGNET": dict(color="#b5541c", marker="o", ls="-"),
    "MAGNET-single market": dict(color="#6b7280", marker="s", ls="-"),
    LASSO: dict(color="#1f5f99", marker="^", ls="-"),
    "MEIG [1]": dict(color="#2f7d4f", marker="D", ls="-"),
}
FMT = "svg"


def _load(name: str) -> dict:
    return json.loads((DATA / name).read_text())


def _finish(fig, ax, path, title, note=None):
    if title:
        ax.set_title(title, loc="left", fontsize=15, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb")
    ax.set_axisbelow(True)
    bottom = 0.0
    if note:
        fig.text(0.01, 0.01, note, fontsize=10, color="#6b7280", va="bottom")
        bottom = 0.035 * (note.count("\n") + 1) + 0.01
    fig.tight_layout(rect=(0, bottom, 1, 1))
    path = path.with_suffix("." + FMT)
    fig.savefig(path, dpi=220 if FMT == "png" else None, facecolor="white")
    plt.close(fig)


def _method_legend(ax, names=tuple(STYLE), **kw):
    ax.legend(handles=[Patch(fc=STYLE[m]["color"], ec=STYLE[m]["color"]) for m in names],
              labels=list(names), frameon=False, **kw)


# ---------------------------------------------------------------- 議題 1：整體比較

F2_CUT = "2024-12-25"      # 第二折評估窗的最後一天（與 results_table._fold2_rows 相同）
BIP_LEARNERS = ("LASSO", "RIDGE", "OLS", "RF", "AdaBoost", "LGBM", "XGBoost", "SVM")   # 依第一折 IC 排序


# 登記的 10 顆（proposal_1209 §8：舊 3 顆加 2026-11-24 補的 7 顆）。之後若再多出種子也不會混進來
MEIG_SEEDS = ("7", "42", "123", "11", "99", "314", "555", "777", "888", "2026")


def _seed_of(path: str) -> str | None:
    m = re.search(r"_s(\d+)(?:/|$)", path)
    return m.group(1) if m else None


def _f2_daily_ic(pattern: str, seeds=None):
    """第二折逐 run 的逐日 IC 與 RankIC。規則同 results_table._fold2_rows：只取 ≤ F2_CUT 的日子，
    50 檔 y 或 y_hat 完全相同的日子略過，各 run 取共同日子。回傳 (日期, 陣列[run, 指標(0=IC, 1=RankIC), 日])。"""
    per = []
    for f in sorted(glob.glob(str(ROOT / pattern), recursive=True)):
        if seeds is not None and _seed_of(f) not in seeds:
            continue
        df = pd.read_csv(f)
        o = {}
        for d, g in df.groupby("target_date"):
            d = str(d)[:10]
            if d > F2_CUT or g.y.nunique() == 1 or g.y_hat.nunique() == 1:
                continue
            o[d] = (np.corrcoef(g.y_hat, g.y)[0, 1], stats.spearmanr(g.y_hat, g.y).statistic)
        if o:
            per.append(o)
    if not per:
        raise FileNotFoundError(pattern)
    k = sorted(set.intersection(*[set(x) for x in per]))
    return k, np.array([[[x[d][i] for d in k] for i in (0, 1)] for x in per])


def _f2_hac(d) -> float:
    """與 results_table._fold2_rows 內的 _hac 相同（第二折主表的逐日 p）。"""
    n = len(d)
    L = int(4 * (n / 100) ** (2 / 9))
    s2 = np.var(d, ddof=1)
    for l in range(1, L + 1):
        s2 += 2 * (1 - l / (L + 1)) * np.cov(d[l:], d[:-l], ddof=1)[0, 1]
    return float(2 * (1 - stats.norm.cdf(abs(d.mean() / (s2 / n) ** 0.5))))


def _overall_rows() -> list[dict]:
    """兩折的 IC、種子 SD 與「MAGNET − 該方法」逐日 IC 差的 HAC p（MAGNET 本身 p = None）。"""
    sys.path.insert(0, str(ROOT / "scripts"))
    import results_table as R  # noqa: E402

    specs = [("MAGNET", "MAGNET", "Exp", ("neural", R.BEST), f"runs/**/*{R.BEST_F2}_s*"),
             ("MAGNET-\nsingle market", "MAGNET-single market", "Exp",
              ("neural", R.SMKT_SA[0]), f"runs/**/*{R.SMKT_SA[1]}_s*")]
    specs += [("LightGBM" if m == "LGBM" else m, LASSO, "Con", ("bip", R.BIP.format(m)),
               (R._latest(f"runs_f2/{R.BIP.format(m)}") or "runs_f2/__missing__"))
              for m in BIP_LEARNERS]
    specs += [("MEIG [1]", "MEIG [1]", "Con", ("neural", "tw50_bl_meig"), "runs/**/*f2_bl_meig_s*")]

    base1 = R.neural_stats(R.BEST)
    kb, PB = _f2_daily_ic(f"runs/**/*{R.BEST_F2}_s*/predictions/test_predictions.csv")
    VB = np.nanmean(PB, axis=0)
    rows = []
    for label, style, group, (kind, key), f2_dir in specs:
        seeds = MEIG_SEEDS if key == "tw50_bl_meig" else None
        if kind == "neural":
            fs = R.find_seeds
            if seeds is not None:     # 只取指定種子：暫時包住 find_seeds，算完還原
                R.find_seeds = lambda arm, _f=fs: {s: d for s, d in _f(arm).items() if s in seeds}
            try:
                st = R.neural_stats(key)
            finally:
                R.find_seeds = fs
        else:
            st = R.nonneural_stats(key)
        k, P = _f2_daily_ic(f"{f2_dir}/predictions/test_predictions.csv", seeds)
        V = np.nanmean(P, axis=0)
        ii = [k.index(d) for d in k if d in set(kb)]
        jj = [kb.index(d) for d in k if d in set(kb)]
        row = dict(label=label, style=style, group=group)
        for m, (mk, sdk, idx) in enumerate((("ic", "ic_sd", 0), ("ric", "ric_sd", 1))):
            p1 = None if key == R.BEST else R.paired_daily(base1, st, mk)[1]
            sd2 = float(np.std(np.nanmean(P[:, idx][:, ii], axis=1), ddof=1)) if P.shape[0] > 1 else np.nan
            dd = VB[idx][jj] - V[idx][ii]
            p2 = None if key == R.BEST else _f2_hac(dd[np.isfinite(dd)])
            sfx = "" if idx == 0 else "_ric"
            row["f1" + sfx] = (st[mk], st[sdk], p1, st["n"])
            row["f2" + sfx] = (float(np.nanmean(V[idx][ii])), sd2, p2, P.shape[0])
        rows.append(row)
    return rows


def overall(out):
    """上格 IC（主指標）、下格 RankIC（次要指標），共用 x 軸。"""
    rows = _overall_rows()
    fp = (lambda p: "—" if p is None else f"{p:.4f}")
    for sfx, nm in (("", "IC"), ("_ric", "RankIC")):
        print(f"議題 1 {nm}（對照 docs/results_table.md 兩折主表）：")
        for r in rows:
            (a, sa, pa, na), (b, sb, pb, nb) = r["f1" + sfx], r["f2" + sfx]
            print(f"  {r['label'].replace(chr(10), ' '):22s} 第一折 {a:+.4f} ± {sa:.4f} p {fp(pa):>6s} (n {na})"
                  f" | 第二折 {b:+.4f} ± {sb:.4f} p {fp(pb):>6s} (n {nb})")

    # 實驗組 2 個、對照組 9 個（[24] 8 個學習器 + MEIG），等距排列
    xs = list(range(len(rows)))
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(12, 7.6), sharex=True,
                                 gridspec_kw=dict(height_ratios=(1, 0.75), hspace=0.12))
    w = 0.38
    for axx, sfx, label_all in ((ax, "", True), (bx, "_ric", False)):
        for x, r in zip(xs, rows):
            c = STYLE[r["style"]]["color"]
            for k, (fold, hatch) in enumerate((("f1", None), ("f2", "///"))):
                v = r[fold + sfx][0]
                xx = x + (k - 0.5) * w
                axx.bar(xx, v, w * 0.92, color=c if hatch is None else "white", edgecolor=c, hatch=hatch, lw=1.3)
                # 下格只標 MAGNET 與 LASSO，避免數字擠在一起
                if label_all or r["label"] in ("MAGNET", "LASSO"):
                    axx.text(xx, max(v, 0) + 0.003, f"{v:.3f}".replace("-", "−"), ha="center", va="bottom",
                             fontsize=8, color="#111827" if r["style"] == "MAGNET" else "#374151",
                             fontweight="bold" if r["style"] == "MAGNET" else "normal")
        axx.spines[["top", "right"]].set_visible(False)
        axx.grid(axis="y", color="#e5e7eb")
        axx.set_axisbelow(True)
        axx.set_ylim(-0.015, 0.18)
        axx.set_yticks([0, 0.05, 0.10, 0.15])
    ax.set_ylabel("Test IC (primary)")
    bx.set_ylabel("Test RankIC (secondary)")
    bx.set_xticks(xs, [r["label"] for r in rows], fontsize=11)
    bx0, bx1 = xs[2] - 0.35, xs[-2] + 0.35
    bx.text((bx0 + bx1) / 2, -0.045, "Bipartite [24] (8 learners)", ha="center", va="top",
            fontsize=11, color="#1f5f99")
    bx.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    ax.legend(handles=[Patch(fc="#6b7280", ec="#6b7280"), Patch(fc="white", ec="#6b7280", hatch="///")],
              labels=["Fold 1 (test 2025)", "Fold 2 (test 2024)"], frameon=False, ncol=2,
              loc="upper right", bbox_to_anchor=(1.0, 0.98))
    ax.set_title("Effect of test period: MAGNET vs. cross-market methods", loc="left", fontsize=15,
                 fontweight="bold")
    fig.text(0.01, 0.01, "Seed means (MAGNET, MAGNET-single market and MEIG 10 seeds each; each [24] learner "
             "one deterministic run). RankIC labels: MAGNET and LASSO only.", fontsize=10, color="#6b7280",
             va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig((out / "eval_plan_overall").with_suffix("." + FMT), dpi=220 if FMT == "png" else None,
                facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 議題 2：資訊來源

def info_source(out):
    # 變因 = 預測用的資訊來源。MAGNET 的「只用台股」就是單市場版本；「只用美股」是融合前把台股表示歸零的版本
    # （proposal_1209 §7，docs/figures/data/eval_us_only.json）；
    # MEIG 原生是跨市場架構，拿掉任一市場等於改它的架構，所以只有台股 + 美股。
    # [24] 三種來源都是原文做過的設定：只用台股 = §5.2.2 同市場對照、只用美股 = 主設定（主表）、
    # 台股 + 美股 = Appendix E（proposal_1209 §1.3）。
    # 2026-12-02：上方加時間軸（每種輸入看得到哪裡），並加一欄「美股舊一天」（議題 3 落後 2 天的實測值：
    # MAGNET、MEIG 保留台股輸入只把美股往前移一天（§2、§8）；[24] 是原文 §5.4 的落後版，只用美股）。
    # 重點：決定價值的是資訊比台股收盤新，不是哪個市場。
    v = _load("eval_bipartite_variants.json")
    lasso, mag = v["models"]["LASSO"]["ic"], v["magnet"]
    uso = _load("eval_us_only.json")["arms"]["MAGNET (US only)"]
    mgs = _load("eval_meig_10seeds.json")["settings"]
    lag = _load("eval_input_lag.json")["methods"]["MAGNET"]["2"]
    srcs = ["TW only", "US only", "TW + US"]
    nan = float("nan")
    cell = {
        # 只用台股 = 單市場版本，2026-12-17 起與 MAGNET 同色（同一個模型）
        (0, 0): ("MAGNET", mag["tw50_smktSA"]["ic"]),
        (1, 0): ("MAGNET", uso["ic"]),
        (2, 0): ("MAGNET", mag["tw50_rgcnSA"]["ic"]),
        (0, 1): (LASSO, lasso["tw"]), (1, 1): (LASSO, lasso["us"]), (2, 1): (LASSO, lasso["both"]),
        (0, 2): None, (1, 2): None, (2, 2): ("MEIG [1]", mgs["fold1"]["ic"]),
    }
    fig, (tl, ax) = plt.subplots(2, 1, figsize=(10, 6.6), gridspec_kw=dict(height_ratios=(1.15, 3.2)))
    # ── 時間軸（台北時間）
    xs = {"c0": 0.0, "uo": 3.0, "uc": 5.0, "o": 7.0, "c1": 9.0}
    tl.set_xlim(-2.6, 9.6); tl.set_ylim(-1.25, 1.55); tl.axis("off")
    tl.plot([-2.4, 9.4], [0, 0], color="#374151", lw=1.2)
    for k, lab in (("c0", "13:30\nTW close (t−1)"), ("uo", "21:30\nUS open"), ("uc", "04:00\nUS close"),
                   ("o", "09:00\nTW open"), ("c1", "13:30\nTW close (t)")):
        tl.plot([xs[k]] * 2, [-0.12, 0.12], color="#374151", lw=1.2)
        tl.text(xs[k], -0.25, lab, ha="center", va="top", fontsize=10)
    tl.annotate("", xy=(xs["c1"], 0.95), xytext=(xs["c0"], 0.95),
                arrowprops=dict(arrowstyle="<->", color="#111827", lw=1.2))
    tl.text((xs["c0"] + xs["c1"]) / 2, 1.02, "Return to predict", ha="center", va="bottom", fontsize=10)
    for x0, x1, y, col, lab in ((-2.4, xs["c0"], 0.42, STYLE["MAGNET"]["color"], "TW info: priced at t−1 close"),
                                (xs["uo"], xs["uc"], 0.42, STYLE[LASSO]["color"], "Last US session: newer")):
        tl.plot([x0, x1], [y, y], color=col, lw=5, solid_capstyle="butt")
        if y > 0.3:
            tl.text((x0 + x1) / 2, y + 0.1, lab, ha="center", va="bottom", fontsize=9, color=col)
        else:
            tl.text(x1 + 0.1, y, lab, ha="left", va="center", fontsize=9, color=col)
    tl.set_title("Effect of information source", loc="left", fontsize=15, fontweight="bold")
    # ── 長條
    w = 0.26
    for i in range(len(srcs)):
        for slot in range(3):
            x = i + (slot - 1) * w
            c = cell[(i, slot)]
            if c is None:
                ax.text(x, 0.003, "n/a", ha="center", va="bottom", fontsize=9, color="#9ca3af")
                continue
            m, val = c
            ax.bar(x, val, w * 0.9, color=STYLE[m]["color"], edgecolor=STYLE[m]["color"])
            ax.text(x, max(val, 0) + 0.003, f"{val:.3f}".replace("-", "−"), ha="center", va="bottom", fontsize=10)
    ax.axhline(0, color="#374151", lw=0.8)
    ax.set_xticks(range(len(srcs)), srcs)
    ax.set_xlim(-0.5, len(srcs) - 0.5)
    ax.set_ylim(-0.025, 0.13)
    ax.set_xlabel("Predictors: which information is used")
    ax.set_ylabel("Test IC (fold 1)")
    _method_legend(ax, names=("MAGNET", LASSO, "MEIG [1]"), loc="upper left")
    _finish(fig, ax, out / "eval_plan_info_source", None,
            note="[24]: TW only = same-market baseline (Sec. 5.2.2), US only = main setting, TW + US = App. E.\n"
                 "MAGNET TW only = single-market version; MAGNET US only drops the TW representation before fusion.\nUS close is 05:00 in winter. Seed means (10 seeds).")


# ---------------------------------------------------------------- 議題 3：資訊時效

def info_lag(out):
    lags = [1, 2, 3, 4]
    # 全部是真實值（proposal_1209 §1.4、§2）。MAGNET 與 MEIG 的落後 2–4 天是重新訓練的延遲版
    # （只換美股層輸入，圖、台股輸入與模型都不變；MAGNET、MEIG 都是 10 顆種子平均，MEIG 見 proposal_1209 §8）。
    # 單市場版本不用美股、不受落後天數影響，畫成水平線，代表「跨市場資訊完全沒有作用」的水準。
    v = _load("eval_bipartite_variants.json")
    lasso, mag = v["models"]["LASSO"]["ic"], v["magnet"]
    nn = _load("eval_input_lag.json")["methods"]
    mg = _load("eval_meig_10seeds.json")["settings"]
    mg = {1: mg["fold1"], **{l: mg[f"lag{l}"] for l in lags[1:]}}
    ref = mag["tw50_smktSA"]["ic"]
    data = {
        "MAGNET": ([nn["MAGNET"][str(l)]["ic"] for l in lags], [nn["MAGNET"][str(l)]["ic_sd"] for l in lags]),
        "MAGNET-single market": ([ref] * 4, None),
        LASSO: ([lasso["us"], lasso["lag2"], lasso["lag3"], lasso["lag4"]], None),
        "MEIG [1]": ([mg[l]["ic"] for l in lags], [mg[l]["ic_sd"] for l in lags]),
    }
    fig, ax = plt.subplots(figsize=(10, 5))
    # MAGNET 落後 2 天以上與單市場重疊，畫在最上層，免得被單市場的方塊蓋住
    zorder = {"MAGNET": 5, LASSO: 4, "MEIG [1]": 3, "MAGNET-single market": 2}
    for m, (ys, sds) in data.items():
        s = STYLE[m]
        ax.plot(lags, ys, color=s["color"], ls=s["ls"], lw=2, marker=s["marker"], ms=6,
                    mfc=s["color"], mew=2, zorder=zorder[m],
                    label=m + (" (no US input)" if m == "MAGNET-single market" else ""))
    ax.set_xticks(lags, ["t−1\n(default)", "t−2", "t−3", "t−4"])
    ax.set_xlim(0.7, 4.3)
    ax.set_ylim(-0.035, 0.13)
    ax.set_xlabel("Lag of US input (trading days)")
    ax.set_ylabel("Test IC (fold 1)")
    ax.legend(frameon=False, loc="upper right")
    _finish(fig, ax, out / "eval_plan_info_lag", "Effect of information timeliness",
            note="Only the US input is lagged; graphs and TW input still use data up to t−1 (as in Sec. 5.4 of [24]).\n"
                 "Seed means (MAGNET and MEIG 10 seeds each).")


def info_window(out):
    """議題 3 改版：輸入視窗長度（proposal_1209 §10）。JSON 還沒產生時略過。"""
    path = DATA / "eval_input_window.json"
    if not path.exists():
        print(f"略過 info_window：沒有 {path.relative_to(ROOT)}")
        return
    r = _load("eval_input_window.json")
    Ts = r["windows"]
    meth = r["methods"]
    fig, ax = plt.subplots(figsize=(7.2, 5.6))      # 簡報左圖右文，寬度縮短
    zorder = {"MAGNET": 5, "MAGNET-single market": 3, "MEIG [1]": 2}
    for m, key in (("MAGNET", "MAGNET"), ("MAGNET-single market", "Single-market"), ("MEIG [1]", "MEIG [1]")):
        s = STYLE[m]
        ys = [meth[key][str(T)]["ic"] for T in Ts]       # 只畫種子平均，不畫標準差（使用者 12-18 指示）
        ax.plot(Ts, ys, color=s["color"], ls=s["ls"], lw=2, marker=s["marker"], ms=6,
                zorder=zorder[m], label=m + (" (no US input)" if key == "Single-market" else ""))
    # [24] 原文只用前一天的美股報酬，沒有多天的輸入：不變動，畫成 T = 1 的點加水平參考線
    s = STYLE[LASSO]
    ax.axhline(r["lasso_T1"]["ic"], color=s["color"], ls="--", lw=1.5, zorder=1)
    ax.plot([1], [r["lasso_T1"]["ic"]], color=s["color"], marker=s["marker"], ms=7, ls="--", lw=1.5, zorder=4,
            label=LASSO + " (previous day only)")
    ax.set_xticks(Ts, [f"{T}\n(default)" if T == 1 else str(T) for T in Ts])
    ax.set_xlim(0.7, Ts[-1] + 0.3)
    ax.set_ylim(-0.02, 0.13)
    ax.set_xlabel("Input window length T (trading days)")
    ax.set_ylabel("Test IC (fold 1)")
    # 圖例放在圖的上方（標題與繪圖區之間，一列四欄），不壓到任何線；順序就是畫的順序：實驗組在前、[24] 最後。
    # 圖寬縮短後一行放不下，括號說明換到第二行
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h, [t.replace(" (", "\n(") for t in lab], frameon=False, ncol=4,
              fontsize=10, loc="lower left", bbox_to_anchor=(0, 1.02), borderaxespad=0,
              handlelength=1.6, handletextpad=0.5, columnspacing=1.0)
    # 標題自己畫，留出圖例的高度（_finish 的標題沒有 pad）
    ax.set_title("Effect of input window length", loc="left", fontsize=15, fontweight="bold", pad=44)
    m20 = r["meig_main_T20"]
    _finish(fig, ax, out / "eval_plan_input_window", None,
            note="Seed means (10 seeds each). Graphs are unchanged; MEIG keeps its 20-day correlation\n"
                 f"graph and feeds the last T days to its GCN and LSTM (its main setting T = 20: IC {m20['ic']:+.3f}).\n"
                 "[24] uses only the previous day's US returns, so it is not varied.")


def info_timing(out):
    # 議題 3 的簡報版（2026-11-26）：兩格。
    #   (a) 美股輸入落後 1–4 天，與 info_lag 同一份資料（MAGNET、MEIG 10 顆；[24] LASSO；單市場畫水平線）
    #   (b) 次日報酬在台股 09:00 開盤切成隔夜跳空與盤中兩段，同一組預測對兩段各自的 IC
    #       （docs/figures/data/eval_check_overnight.json，scripts/check_overnight.py --write，proposal_1209 §9.4）
    # 兩格共用縱軸，總報酬的 IC（(a) 的 t−1）可以直接和隔夜、盤中比。
    v = _load("eval_bipartite_variants.json")
    lasso, mag = v["models"]["LASSO"]["ic"], v["magnet"]
    nn = _load("eval_input_lag.json")["methods"]
    mg = _load("eval_meig_10seeds.json")["settings"]
    lags = [1, 2, 3, 4]
    mg = {1: mg["fold1"], **{l: mg[f"lag{l}"] for l in lags[1:]}}
    ref = mag["tw50_smktSA"]["ic"]
    lag_ic = {
        "MAGNET": [nn["MAGNET"][str(l)]["ic"] for l in lags],
        "MAGNET-single market": [ref] * 4,
        LASSO: [lasso["us"], lasso["lag2"], lasso["lag3"], lasso["lag4"]],
        "MEIG [1]": [mg[l]["ic"] for l in lags],
    }
    ov = _load("eval_check_overnight.json")["methods"]
    okey = {LASSO: "LASSO [24]"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.9), sharey=True, gridspec_kw=dict(width_ratios=(1.25, 1)))
    zorder = {"MAGNET": 5, LASSO: 4, "MEIG [1]": 3, "MAGNET-single market": 2}
    for m, ys in lag_ic.items():
        s_ = STYLE[m]
        a1.plot(lags, ys, color=s_["color"], ls=s_["ls"], lw=2, marker=s_["marker"], ms=6, mfc=s_["color"],
                mew=2, zorder=zorder[m], label=m + (" (no US input)" if m == "MAGNET-single market" else ""))
    a1.set_xticks(lags, ["t−1\n(default)", "t−2", "t−3", "t−4"])
    a1.set_xlim(0.7, 4.3)
    a1.set_xlabel("(a) Lag of US input (trading days)")
    a1.set_ylabel("Test IC (fold 1)")
    a1.legend(frameon=False, loc="upper right", fontsize=10)
    w = 0.2
    for xi, leg in enumerate(("gap", "int")):
        for mi, m in enumerate(STYLE):
            val = ov[okey.get(m, m)][f"ic_{leg}"]["mean"]
            x = xi + (mi - 1.5) * w
            a2.bar(x, val, w * 0.9, color=STYLE[m]["color"], edgecolor=STYLE[m]["color"])
            a2.text(x, max(val, 0) + 0.003, f"{val:.3f}".replace("-", "−"), ha="center", va="bottom", fontsize=8)
    a2.set_xticks([0, 1], ["Overnight\n13:30 → 09:00", "Intraday\n09:00 → 13:30"])
    a2.set_xlim(-0.55, 1.55)
    a2.set_xlabel("(b) Part of the next-day return (TW time)")
    a2.set_ylim(-0.035, 0.19)
    a1.set_title("Effect of information timeliness", loc="left", fontsize=15, fontweight="bold")
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e7eb")
        ax.set_axisbelow(True)
    note = ("(a) Only the US input is lagged; graphs and TW input still use data up to t−1 (as in Sec. 5.4 of [24]). "
            "(b) The same forecasts, scored against the\nmove before TW's 09:00 open and the move after it. "
            "Seed means (MAGNET and MEIG 10 seeds each).")
    fig.text(0.01, 0.01, note, fontsize=10, color="#6b7280", va="bottom")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig((out / "eval_plan_info_timing").with_suffix("." + FMT), dpi=220 if FMT == "png" else None,
                facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 議題 4：市場狀態

def market_state(out):
    qs = ["Q1\n(calm)", "Q2", "Q3", "Q4", "Q5\n(large move)"]
    # 全部是真實值：各組的平均逐日 IC。不畫誤差線（四條線疊在一起太亂），標準誤的大小寫在圖下的註記
    methods = _load("eval_market_state.json")["methods"]
    key = {LASSO: "LASSO [24]"}                     # JSON 裡的名稱
    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(qs))
    se_max = 0.0
    for m, s in STYLE.items():
        cells = methods[key.get(m, m)]["ic"]
        se_max = max(se_max, *(c["se"] for c in cells))
        ax.plot(x, [c["mean"] for c in cells], color=s["color"], ls=s["ls"], lw=2, marker=s["marker"], ms=6,
                mfc=s["color"], mew=2, label=m)
    ax.set_xticks(x, qs)
    ax.set_xlabel("Size of last night's US move: quintile of |equal-weighted US return|")
    ax.set_ylabel("Mean daily IC (fold 1)")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    _finish(fig, ax, out / "eval_plan_market_state", "Effect of market state",
            note=f"Each point averages about 49 days; its standard error is 0.01–{se_max:.2f}, "
                 f"so gaps smaller than about 0.05 are within noise.\n"
                 f"Seed means (MAGNET 10 seeds, MEIG 3 seeds; computed before MEIG was extended to 10).")


def market_state_signed(out):
    # 議題 4 的延伸（proposal_1209 §5）：Q1 跌最多、Q5 漲最多；兩端都是大波動，看傳導是否不對稱
    d = _load("eval_market_state_signed.json")
    methods = d["methods"]
    key = {LASSO: "LASSO [24]"}
    qs = [f"Q{c['q']}\n({c['mean']:+.1f}%)".replace("-", "−") for c in d["quintiles"]]
    qs[0] = qs[0].replace("Q1", "Q1 drop")
    qs[-1] = qs[-1].replace("Q5", "Q5 rally")
    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(qs))
    for m, s in STYLE.items():
        cells = methods[key.get(m, m)]["ic"]
        ax.plot(x, [c["mean"] for c in cells], color=s["color"], ls=s["ls"], lw=2, marker=s["marker"], ms=6,
                mfc=s["color"], mew=2, label=m)
    ax.set_xticks(x, qs)
    ax.set_xlabel("Last night's US move: quintile of signed equal-weighted US return (group mean)")
    ax.set_ylabel("Mean daily IC (fold 1)")
    ax.legend(frameon=False, ncol=2, loc="upper center")
    _finish(fig, ax, out / "eval_plan_market_state_signed", "Effect of market state: drop vs. rally",
            note="Each point averages about 49 days (standard error 0.01–0.04). Q5 − Q1 is not significant "
                 "for any method (Welch t, p ≥ 0.35).\n"
                 "Seed means (MAGNET 10 seeds, MEIG 3 seeds; computed before MEIG was extended to 10).")


# ---------------------------------------------------------------- 議題 5：個股與美股的對應

def stock_linkage(out):
    # 變因 = 台股與美股的對應關係（proposal_1209 §6）。逐日 IC 拆成每檔的 z(ŷ)·z(y) 相加，
    # 長條是組內每檔的平均貢獻；方法在每檔都一樣好時，各組都等於它的全期 IC。
    # 2026-11-26 依教授意見重排：前兩欄是 50 檔依有無美股對應分成兩組（ADR 配對 7、未配對 43），
    # 虛線之後是未配對 43 檔依產業拆開；命名統一用 ADR-paired / Unpaired，產業組不再單獨掛 unpaired。
    # 圖註不放檢定（教授 11-25：名目值即可）。
    d = _load("eval_stock_linkage.json")
    lv = d["levels"]
    key = {LASSO: "LASSO [24]"}
    groups = [("ADR-paired", "ADR-paired"), ("Unpaired (all 43)", "Unpaired"),
              ("Unpaired electronics", "Electronics"), ("Financials", "Financials"), ("Traditional", "Traditional")]
    labels = [f"{lab}\n({d['groups'][g]['n']})" for g, lab in groups]
    xs = [0.0, 1.0, 2.35, 3.35, 4.35]
    fig, ax = plt.subplots(figsize=(10, 5))
    w = 0.2
    for x0, (g, _) in zip(xs, groups):
        for mi, m in enumerate(STYLE):
            c = lv[key.get(m, m)]["ic"][g]
            x = x0 + (mi - 1.5) * w
            ax.bar(x, c["mean"], w * 0.9, color=STYLE[m]["color"], edgecolor=STYLE[m]["color"])
            ax.text(x, max(c["mean"], 0) + 0.003, f"{c['mean']:.3f}".replace("-", "−"), ha="center",
                    va="bottom", fontsize=7)
    ax.axvline((xs[1] + xs[2]) / 2, color="#9ca3af", ls=":", lw=1.2)
    ax.set_xticks(xs, labels)
    ax.set_xlim(xs[0] - 0.55, xs[-1] + 0.55)
    ax.set_ylim(-0.02, 0.33)
    # 第二層橫軸標籤：虛線左邊是 50 檔依有無對應分兩組，右邊是未配對 43 檔依產業拆開
    for xc, txt in (((xs[0] + xs[1]) / 2, "All 50 stocks, by US counterpart"),
                    (xs[3], "Unpaired stocks, by industry")):
        ax.annotate(txt, xy=(xc, 0), xycoords=("data", "axes fraction"), xytext=(0, -46),
                    textcoords="offset points", ha="center", va="top", fontsize=13)
    ax.set_ylabel("Per-stock contribution to IC (fold 1)")
    _method_legend(ax, loc="upper right", ncol=1)          # 單欄放右上，避開虛線
    _finish(fig, ax, out / "eval_plan_stock_linkage", "Effect of US counterpart",
            note="Daily IC = mean over the 50 stocks of z(ŷ)·z(y); each bar averages that term over the group, "
                 "so a method equally good on every stock\nshows its overall IC in every group. "
                 "Seed means (MAGNET 10 seeds; MEIG 3 seeds, computed before MEIG was extended to 10).")


# ---------------------------------------------------------------- 備用頁

def topk_trading(out):
    """第四項評估：Top-k 多空交易模擬（scripts/topk_trading_eval.py；毛、無成本、第一折）。"""
    r = _load("eval_topk_trading.json")
    ks = r["ks"]
    # 直排兩格，配合 proposal_1223 p27 左半版面（約 5.8 x 5.6 in；右半是文字）；標題由投影片提供
    fig, axes = plt.subplots(2, 1, figsize=(5.8, 5.6), sharex=True)
    for ax, col, ttl in ((axes[0], "r_int", "Open-to-close (tradable)"),
                         (axes[1], "r_tot", "Close-to-close (not tradable)")):
        for m in STYLE:
            rows = r["methods"][m][col]
            ys = [rows[str(k)]["sharpe"] for k in ks]
            s = STYLE[m]
            ax.plot(range(len(ks)), ys, color=s["color"], lw=2, marker=s["marker"], ms=5,
                    label=m + (" (no US input)" if m == "MAGNET-single market" else ""))
        ax.axhline(0, color="#374151", lw=0.8)
        ax.set_xticks(range(len(ks)), [str(k) for k in ks])
        ax.set_title(ttl, loc="left", fontsize=11)
        ax.set_ylabel("Sharpe (gross)", fontsize=10)
        ax.tick_params(labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e7eb"); ax.set_axisbelow(True)
    axes[1].set_xlabel("k (stocks per side)", fontsize=10)
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.42), ncol=2, fontsize=9)
    fig.text(0.01, 0.005, "Annualized, no costs. Fold 1 (246 days); seed means (10 seeds).",
             fontsize=8, color="#6b7280", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig((out / "eval_plan_topk_trading").with_suffix("." + FMT), dpi=220 if FMT == "png" else None,
                facecolor="white")
    plt.close(fig)


def ablation(out):
    # 真實數字：proposal §83.3、§83.4、scripts/sa_us_graph_eval.py（第一折 IC，種子平均 ± 種子 SD）
    arms = [("MAGNET", 0.1127, 0.0039, None),
            ("w/o relational\nTW layer", 0.1090, 0.0051, "//"),
            ("w/o US\nintra-layer graph", 0.1027, 0.0034, ".."),
            ("MAGNET-\nsingle market", 0.0250, 0.0021, "--")]
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (lab, v, sd, h) in enumerate(arms):
        ax.bar(i, v, 0.6, color="#b5541c" if h is None else "white",
               edgecolor="#b5541c", hatch=h, lw=1.5)
        ax.text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=11)
    ax.set_xticks(range(len(arms)), [a[0] for a in arms])
    ax.set_ylabel("Test IC (fold 1, mean of 10 seeds)")
    _finish(fig, ax, out / "eval_plan_ablation", "Ablation: where the gain comes from",
            note="Real results. Fold 2 and RankIC are reported in the text.")


def cum_ic(out):
    """第一折累積逐日 IC（真實）：主結果、[24] LASSO、MEIG [1]。資料讀取方式與主表（results_table.py）相同。
    2026-11-23 起議題 1 改用 eval_plan_overall，這張不再放進評估章節（累積曲線會誇大逐日差距）。"""
    sys.path.insert(0, str(ROOT / "scripts"))
    import results_table as R  # noqa: E402
    specs = [("MAGNET", R.neural_stats("tw50_rgcnSA")),
             (LASSO, R.nonneural_stats(R.BIP.format("LASSO"))),
             ("MEIG [1]", R.neural_stats("tw50_bl_meig"))]
    fig, ax = plt.subplots(figsize=(10, 5))
    for m, st in specs:
        v = np.nan_to_num(np.asarray(st["daily_ic"], float))
        dates = np.asarray([np.datetime64(str(d)[:10]) for d in st["dates"]])
        c = np.cumsum(v)
        s = STYLE[m]
        ax.plot(dates, c, color=s["color"], ls="-", lw=2, marker=s["marker"], ms=6, mfc=s["color"],
                mew=2, markevery=40, label=f"{m} (mean IC {np.nanmean(st['daily_ic']):.3f})")
        ax.text(dates[-1], c[-1], f"  {c[-1]:.1f}", va="center", color=s["color"], fontsize=11)
    ax.set_xlabel("Test-period trading date (fold 1, 2025)")
    ax.set_ylabel("Cumulative daily IC")
    ax.legend(frameon=False, loc="upper left")
    _finish(fig, ax, out / "eval_plan_cum_ic", "Temporal stability: cumulative daily IC",
            note="Real results. MAGNET and MEIG: 10-seed means.")


def main():
    global FMT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/figures/discussion")
    ap.add_argument("--fmt", choices=["svg", "png"], default="svg", help="png 給簡報用")
    a = ap.parse_args()
    FMT = a.fmt
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in (overall, info_source, info_lag, info_window, info_timing, market_state, market_state_signed, stock_linkage,
              ablation, cum_ic, topk_trading):
        f(out)
    print(f"寫入 {out}（{FMT}）")


if __name__ == "__main__":
    main()
