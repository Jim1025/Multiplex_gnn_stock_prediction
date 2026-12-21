"""
gen_method_phase_pages.py — 方法章節逐階段頁與完整範例的插圖（2026-12-19）

教授意見：各階段頁不放實例圖，三個階段講完後放一個完整範例；多用圖、少用字。
所以分成三類圖：

  method_why_what_how
      MAGNET concept 頁用：每一列由左至右「為什麼（觀察）→ 需要什麼 → MAGNET 哪一階段怎麼做」，
      第二列對應 Problem 頁的 P1–P3（教授 12-08：先講 why，再講要做什麼、怎麼做）。
  method_phases_concept
      三個階段合併成一張，由左至右；每一步上方寫「為什麼」，圖本身是「做什麼」。不含實例數字。
  example_day_<YYYYMMDD>
      完整範例：同一天 50 檔：三條路徑因股而異、關掉一條路徑的 IC、依 ŷ 分五組的實際報酬。

數字全部讀自 docs/figures/data/method_example_<date>.json（scripts/method_example_extract.py 寫出），
樣式與小工具取自 gen_method_slide_figures.py，兩支腳本的圖放在同一頁時顏色一致。
路徑編號依簡報：① common factor（macro）、② ADR identity、③ residual coupling（後兩條是 micro）。
JSON 的 t1 / t2 / t3 是舊編號：t1 = ADR identity、t2 = common factor、t3 = residual。

用法：
    .venv/bin/python scripts/gen_method_phase_pages.py [--date 2025-09-16] [--fmt svg|png] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_method_slide_figures as base  # noqa: E402
from gen_method_slide_figures import (C1, C2, C3, EN, FAINT, INK, MUTED, PANEL, TW, TW_L, US, US_L,  # noqa: E402
                                      arrow, box, node, plt)
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WHY = "#8a5a00"          # 「為什麼」的字色：深黃褐，和圖中路徑顏色區隔


def why(ax, x, y, text, ha="center", fs=10.5):
    """每一步上方的「Why:」標籤。"""
    ax.text(x, y, "Why: " + text, ha=ha, va="center", fontsize=fs, color=WHY, style="italic", linespacing=1.25)


def canvas(figsize):
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes([0, 0, 1, 1])
    w = figsize[0] / figsize[1]
    ax.set_xlim(0, w); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax, w


# ═════════════════════════════════════════════════════════════ 方法的邏輯：為什麼 → 需要什麼 → 怎麼做
def method_logic(out: Path) -> None:
    """MAGNET concept 頁用：每一列由左至右讀「因為看到什麼 → 所以需要什麼 → MAGNET 哪一階段怎麼做」。

    第二列直接對應 Problem 頁的 P1–P3；第一、三列是讓第二列能運作、能被評估的前提與出口。
    第一列的寬窄依實際資料：2019–2025 日報酬標準差中位數，美股 30 檔 2.4%、台股 50 檔 1.6%。
    """
    # proposal_1223 第 15 頁：標題、副標與 Problem 句已在投影片上，圖只放三列，尺寸配合 Problem 句下方的空間
    fig, a, W = canvas((12.9, 5.5))
    cols = ((0.45, "Why: what we observe", WHY), (1.25, "What we need", INK), (1.965, "How: MAGNET", INK))
    for x, s, c in cols:
        a.text(x, 0.955, s, ha="center", va="center", fontsize=12, color=c, fontweight="bold",
               style="italic" if c == WHY else "normal")
    rows = ((0.65, 0.91), (0.33, 0.63), (0.01, 0.31))
    for k, (y0, y1) in enumerate(rows):
        a.add_patch(FancyBboxPatch((0.01, y0), W - 0.02, y1 - y0, boxstyle="round,pad=0.004,rounding_size=0.02",
                                   fc=PANEL[k][0], ec="none", zorder=0))
        ym = (y0 + y1) / 2
        arrow(a, (0.865, ym), (0.915, ym), color=MUTED, lw=2, ms=13)
        arrow(a, (1.565, ym), (1.615, ym), color=MUTED, lw=2, ms=13)

    def body(x, y, s, fs=10.5, c=INK):
        a.text(x, y, s, ha="left", va="center", fontsize=fs, color=c, linespacing=1.35)

    def chip(k, y0, y1, name, lines):
        x0, x1 = 1.625, W - 0.025
        a.add_patch(FancyBboxPatch((x0, y0 + 0.02), x1 - x0, y1 - y0 - 0.04,
                                   boxstyle="round,pad=0.004,rounding_size=0.02", fc="white", ec=PANEL[k][1],
                                   lw=1.6, zorder=2))
        a.add_patch(FancyBboxPatch((x0, y0 + 0.02), 0.045, y1 - y0 - 0.04, boxstyle="square,pad=0",
                                   fc=PANEL[k][1], ec="none", zorder=3))
        a.text(x0 + 0.0225, (y0 + y1) / 2, str(k + 1), ha="center", va="center", fontsize=17, color="white",
               fontweight="bold", zorder=4)
        a.text(x0 + 0.065, y1 - 0.06, name, ha="left", va="center", fontsize=9.5, color=INK, fontweight="bold",
               zorder=4)
        a.text(x0 + 0.065, (y0 + y1) / 2 - 0.025, lines, ha="left", va="center", fontsize=10, color=INK,
               linespacing=1.4, zorder=4)

    # ── 列 1：兩市場刻度不同、各自有相關股 → 同一空間的狀態 → SLE
    y0, y1 = rows[0]; ym = (y0 + y1) / 2
    gx = np.linspace(-1, 1, 80)
    base_y = y0 + 0.04
    for sd, col, lab, lx in ((0.42, US, "US", 0.06), (0.27, TW, "TW", 0.215)):
        yy = base_y + 0.15 * np.exp(-gx ** 2 / (2 * sd ** 2)) * (0.27 / sd) ** 0.9 * 0.55
        a.fill_between(0.145 + 0.12 * gx, base_y, yy, color=col, alpha=0.18, lw=0, zorder=2)
        a.plot(0.145 + 0.12 * gx, yy, color=col, lw=1.4, zorder=3)
    a.plot([0.025, 0.265], [base_y, base_y], color=MUTED, lw=0.8, zorder=3)
    a.text(0.145, base_y + 0.095, "TW", ha="center", va="bottom", fontsize=10, color=TW, fontweight="bold")
    a.text(0.045, base_y + 0.03, "US", ha="center", va="bottom", fontsize=10, color=US, fontweight="bold")
    body(0.29, ym, "US and TW returns differ in scale\n(daily sd 2.4% vs. 1.6%);\nstocks move with related stocks")
    box(a, 0.935, y0 + 0.035, 0.15, y1 - y0 - 0.07, "", fc="white")
    rng = np.random.default_rng(5)
    for c in (US, TW):
        p = rng.uniform([0.95, y0 + 0.055], [1.07, y1 - 0.055], size=(6, 2))
        a.scatter(p[:, 0], p[:, 1], s=18, color=c, lw=0, zorder=5)
    body(1.105, ym, "one comparable state\nper stock")
    chip(0, y0, y1, "SLE: Shared Latent Encoding", "BatchNorm + one LSTM;\nUS GATv2, TW R-GCN")

    # ── 列 2：P1–P3 → 三條路徑 → FEC
    y0, y1 = rows[1]; ym = (y0 + y1) / 2
    ux = np.linspace(0.04, 0.25, 6); tx = np.linspace(0.04, 0.25, 7)
    uy, ty = y1 - 0.055, y0 + 0.05
    a.add_patch(FancyBboxPatch((0.03, uy - 0.02), 0.23, 0.04, boxstyle="round,pad=0.002,rounding_size=0.015",
                               fc=C2, alpha=0.18, ec="none", zorder=1))
    for x, w in zip(tx, [3.2, 1.0, 2.2, 0.5, 1.6, 2.8, 0.8]):          # 大盤：每檔線寬不同
        a.plot([x, x], [uy - 0.02, ty + 0.015], color=C2, lw=w, alpha=0.55, zorder=2)
    a.plot([ux[2], tx[2]], [uy, ty], color=C1, lw=2.6, zorder=3)        # 已知配對
    for (i, j) in ((4, 5), (0, 3)):                                     # 未知連結
        a.plot([ux[i], tx[j]], [uy, ty], color=C3, lw=1.4, ls=(0, (2, 2)), zorder=3)
        a.text(ux[i] + (tx[j] - ux[i]) * 0.35 + 0.022, uy + (ty - uy) * 0.35, "?", ha="left", va="center",
               fontsize=11, color=C3,
               fontweight="bold")
    for x in ux:
        node(a, (x, uy), US, r=0.014)
    for x in tx:
        node(a, (x, ty), TW, r=0.014)
    a.text(0.275, uy, "US", ha="left", va="center", fontsize=9.5, color=US, fontweight="bold")
    a.text(0.275, ty, "TW", ha="left", va="center", fontsize=9.5, color=TW, fontweight="bold")
    body(0.33, ym + 0.065, "P1  the US market moves every TW\n      stock by a different amount", c=C2)
    body(0.33, ym - 0.015, "P2  7 TW stocks have an ADR", c=C1)
    body(0.33, ym - 0.075, "P3  other US–TW links unknown", c=C3)
    # 需要：三條路徑匯入 j
    j = (1.075, ym - 0.005)
    for (sx_, sy_), col, ls in (((0.965, ym + 0.085), C2, "-"), ((0.965, ym - 0.005), C1, "-"),
                                ((0.965, ym - 0.095), C3, (0, (2, 2)))):
        a.add_patch(FancyArrowPatch((sx_, sy_), (j[0] - 0.02, j[1] + (sy_ - j[1]) * 0.15), arrowstyle="-|>",
                                    mutation_scale=11, color=col, lw=2, ls=ls, shrinkA=0, shrinkB=0, zorder=3))
    for (yy_, s, col) in ((ym + 0.085, "①", C2), (ym - 0.005, "②", C1), (ym - 0.095, "③", C3)):
        a.text(0.958, yy_, s, ha="right", va="center", fontsize=11, color=col, fontweight="bold")
    node(a, j, TW, r=0.02, text="j", fs=10)
    body(1.105, ym, "① each stock's share of the US move\n② the 7 known pairs\n"
         "③ learned links on what ① leaves\n+ weigh against own TW state", fs=10)
    chip(1, y0, y1, "FEC: Factor-Exposure Coupling",
         r"①$\,\gamma_j\,\bar h_1$ + ②$\,\alpha_j\,h_{1,p(j)}$ + ③$\,\sum_i B_{ij}(h_{1i}-\bar h_1)$"
         "\n" r"a gate $g_j$ mixes in the TW state $h_{2j}$")

    # ── 列 3：目標是每天 50 檔、日 IC → 同一尺度的預測 → CRP
    y0, y1 = rows[2]; ym = (y0 + y1) / 2
    vals = np.array([0.6, -0.3, 1.0, 0.2, -0.8, 0.4, -0.1, 0.7, -0.5, 0.1])
    bx = 0.04 + np.arange(10) * 0.022
    a.bar(bx, vals * 0.07, bottom=ym - 0.005, width=0.015, color=TW_L, edgecolor=TW, lw=0.8, zorder=2)
    a.plot([0.025, 0.255], [ym - 0.005, ym - 0.005], color=MUTED, lw=0.8, zorder=3)
    a.text(0.15, y1 - 0.04, "day t, 50 TW stocks", ha="center", va="center", fontsize=9.5, color=TW,
           fontweight="bold")
    body(0.29, ym, "Goal: predict 50 TW stocks each day,\njudged by daily IC\n"
         "(relative size and spacing)")
    # 需要：同一尺度的預測與實際報酬的散布
    rng = np.random.default_rng(11)
    px = rng.normal(0, 1, 22); py = 0.45 * px + rng.normal(0, 0.8, 22)
    sxp = lambda v: 1.01 + 0.06 * v / 2.2
    syp = lambda v: ym + 0.09 * v / 2.4
    a.add_patch(FancyBboxPatch((0.935, y0 + 0.035), 0.15, y1 - y0 - 0.07, boxstyle="square,pad=0", fc="white",
                               ec=INK, lw=0.9, zorder=2))
    a.scatter(sxp(px), syp(py), s=10, color=TW, lw=0, zorder=3)
    xl = np.array([-2.2, 2.2])
    a.plot(sxp(xl), syp(0.45 * xl), color=INK, lw=1.1, ls=(0, (3, 2)), zorder=4)
    a.text(1.01, y0 + 0.022, "predicted ŷ", ha="center", va="top", fontsize=8, color=MUTED)
    body(1.105, ym, "all 50 predictions\non one scale")
    chip(2, y0, y1, "CRP: Cross-Sectional Return Prediction",
         "one shared head;\nloss: MSE + RankNet + variance;\nselect by validation IC")
    base.save(fig, "method_why_what_how", out)


# ═════════════════════════════════════════════════════════════ 三階段合併概念圖
def _phase_bg(a, k, x0, x1, title):
    """一個階段的色塊：底色、左上角編號、標題（顏色同 MAGNET concept 頁）。"""
    bg, tab = PANEL[k]
    a.add_patch(FancyBboxPatch((x0, 0), x1 - x0, 1, boxstyle="square,pad=0", fc=bg, ec="none", zorder=0))
    a.add_patch(Polygon([(x0, 1), (x0 + 0.06, 1), (x0 + 0.06, 0.915), (x0, 0.895)], closed=True, fc=tab,
                        ec="none", zorder=1))
    a.text(x0 + 0.03, 0.955, str(k + 1), ha="center", va="center", fontsize=18, color="white", fontweight="bold",
           zorder=2)
    a.text(x0 + 0.075, 0.955, title, ha="left", va="center", fontsize=12, color=INK, fontweight="bold")


def phases_concept(out: Path) -> None:
    """三個階段放在同一張圖，由左至右；每一步上方是「為什麼」，圖本身是「做什麼」。不含實例數字。"""
    fig, a, W = canvas((13.0, 5.6))
    P1, P2, P3 = (0.0, 0.64), (0.655, 1.615), (1.63, W)
    _phase_bg(a, 0, *P1, "Shared Latent Encoding")
    _phase_bg(a, 1, *P2, "Factor-Exposure Coupling")
    _phase_bg(a, 2, *P3, "Cross-Sectional Return Prediction")

    # ── Phase 1：兩個市場 → 同一套正規化與 LSTM → 各市場加入鄰居 → h₁、h₂
    for y0, col, amp, lab in ((0.66, US, 1.0, "US 30"), (0.30, TW, 0.45, "TW 50")):
        vals = np.array([0.9, 0.55, 0.3, 0.1, -0.15, -0.4, -0.7]) * amp * 0.10
        xs = 0.035 + np.arange(len(vals)) * 0.018
        a.bar(xs, vals, bottom=y0, width=0.013, color=col, alpha=0.85, zorder=2)
        a.plot([0.02, 0.16], [y0, y0], color=MUTED, lw=0.8, zorder=2)
        a.text(0.09, y0 + (0.12 if col == US else 0.075), lab, ha="center", fontsize=11, color=col,
               fontweight="bold")
    a.text(0.09, 0.17, "returns,\ndifferent scales", ha="center", va="center", fontsize=9, color=MUTED,
           linespacing=1.2)
    box(a, 0.20, 0.40, 0.17, 0.16, "BatchNorm\n+ one LSTM", fs=10.5)
    a.text(0.285, 0.375, "same weights,\nboth markets", ha="center", va="top", fontsize=9, color=MUTED,
           linespacing=1.2)
    arrow(a, (0.16, 0.66), (0.198, 0.53), color=US, lw=1.8, ms=11)
    arrow(a, (0.16, 0.30), (0.198, 0.43), color=TW, lw=1.8, ms=11)
    why(a, 0.27, 0.865, "returns\ndiffer in scale", fs=9.5)
    cu, s = np.array([0.50, 0.64]), 0.6
    us = [cu + s * (np.array(p) - (0.96, 0.68)) for p in
          [(0.89, 0.72), (0.99, 0.80), (1.07, 0.68), (0.96, 0.60), (0.85, 0.56)]]
    wts = {(0, 1): 3.0, (0, 3): 1.0, (1, 2): 2.2, (2, 3): 0.8, (3, 4): 2.6, (0, 4): 0.7, (1, 3): 1.3}
    for (i, j), lw in wts.items():
        a.plot(*np.array([us[i], us[j]]).T, color=US, lw=lw, alpha=0.75, zorder=2, solid_capstyle="round")
    for p in us:
        node(a, p, US, r=0.017)
    a.text(0.50, 0.785, "US: correlated stocks,\nlearned weights (GATv2)", ha="center", va="center", fontsize=9,
           color=US, linespacing=1.2)
    ct = np.array([0.50, 0.31])
    g1 = [ct + s * (np.array(p) - (0.96, 0.25)) for p in [(0.85, 0.28), (0.95, 0.31), (0.90, 0.20)]]
    g2 = [ct + s * (np.array(p) - (0.96, 0.25)) for p in [(1.02, 0.28), (1.07, 0.19)]]
    for g in (g1, g2):
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a.plot(*np.array([g[i], g[j]]).T, color=TW, lw=1.4, alpha=0.8, zorder=2)
        for p in g:
            node(a, p, TW, r=0.017)
    a.text(0.50, 0.235, "TW: same industry,\nmean of peers (R-GCN)", ha="center", va="top", fontsize=9, color=TW,
           linespacing=1.2)
    arrow(a, (0.372, 0.51), (0.425, 0.59), color=MUTED, lw=1.6, ms=11)
    arrow(a, (0.372, 0.45), (0.425, 0.33), color=MUTED, lw=1.6, ms=11)
    why(a, 0.50, 0.865, "a stock moves\nwith related stocks", fs=9.5)

    # ── Phase 2：① 共同因子、② 自己的 ADR、③ 學出來的連結 → 相加 → 閘門
    X = P2[0]
    y1, y2, y3 = 0.78, 0.60, 0.42
    ys = np.linspace(y1, y3, 5)
    tsm = 2
    for k, y in enumerate(ys):
        node(a, (X + 0.045, y), "#1f5c39" if k == tsm else US, r=0.016)
    a.text(X + 0.045, ys[tsm] - 0.022, "TSM", ha="center", va="top", fontsize=8, color=INK, fontweight="bold")
    a.text(X + 0.045, 0.855, "US\nstates", ha="center", va="center", fontsize=9, color=US, fontweight="bold",
           linespacing=1.05)
    # 從 Phase 1 接過來
    arrow(a, (0.58, 0.64), (X + 0.022, 0.64), color=US, lw=1.8, ms=11, z=5)
    a.text(0.615, 0.655, "$h_1$", ha="center", va="bottom", fontsize=11, color=US)
    arrow(a, (0.575, 0.31), (P1[1] - 0.005, 0.31), color=TW, lw=1.8, ms=11, z=5)
    a.text(0.605, 0.325, "$h_2$", ha="center", va="bottom", fontsize=11, color=TW)
    # ①
    for y in ys:
        a.plot([X + 0.06, X + 0.17], [y, y1], color=C2, lw=0.8, alpha=0.45, zorder=1)
    box(a, X + 0.17, y1 - 0.04, 0.12, 0.08, r"mean $\bar h_1$", fs=10, ec=C2)
    box(a, X + 0.40, y1 - 0.04, 0.09, 0.08, r"$\times\,\gamma_j$", fs=11, ec=C2)
    arrow(a, (X + 0.29, y1), (X + 0.40, y1), color=C2, lw=1.8, ms=11)
    why(a, X + 0.15, y1 + 0.085, "① one US move, unequal effect", ha="left", fs=9.5)
    # ②
    box(a, X + 0.40, y2 - 0.04, 0.09, 0.08, r"$\times\,\alpha_j$", fs=11, ec=C1)
    arrow(a, (X + 0.062, y2), (X + 0.40, y2), color=C1, lw=2.2, ms=11)
    a.text(X + 0.27, y2 + 0.012, "own ADR", ha="center", va="bottom", fontsize=9.5, color=C1)
    why(a, X + 0.15, y2 + 0.088, "② 7 links known\n(same company)", ha="left", fs=9.5)
    # ③
    for k, y in enumerate(ys):
        if k != tsm:
            a.plot([X + 0.06, X + 0.17], [y, y3], color=C3, lw=0.8, alpha=0.5, ls=(0, (2, 2)), zorder=1)
    box(a, X + 0.17, y3 - 0.04, 0.10, 0.08, r"$-\,\bar h_1$", fs=10.5, ec=C3)
    box(a, X + 0.33, y3 - 0.04, 0.19, 0.08, r"learned $\sum_i B_{ij}\,(\cdot)$", fs=9.5, ec=C3)
    arrow(a, (X + 0.27, y3), (X + 0.33, y3), color=C3, lw=1.8, ms=11)
    a.text(X + 0.22, y3 - 0.055, "what ① leaves", ha="center", va="top", fontsize=8.5, color=C3)
    why(a, X + 0.15, y3 + 0.085, "③ other links unknown", ha="left", fs=9.5)
    # 相加 → 閘門 → h_f
    plus = (X + 0.615, y2)
    for p0, col in (((X + 0.49, y1), C2), ((X + 0.49, y2), C1), ((X + 0.52, y3), C3)):
        arrow(a, p0, (plus[0] - 0.022, plus[1] + (p0[1] - plus[1]) * 0.10), color=col, lw=1.8, ms=11)
    a.add_patch(plt.Circle(plus, 0.022, fc="white", ec=INK, lw=1.2, zorder=4))
    a.text(*plus, "+", ha="center", va="center", fontsize=13, color=INK, zorder=5)
    a.text(plus[0], plus[1] - 0.035, r"$\hat h_{1j}$", ha="center", va="top", fontsize=10.5, color=INK)
    box(a, X + 0.69, y2 - 0.06, 0.12, 0.12, "gate $g_j$", fs=10.5)
    arrow(a, (plus[0] + 0.022, y2), (X + 0.69, y2), color=INK, lw=1.6, ms=11)
    arrow(a, (X + 0.75, 0.30), (X + 0.75, y2 - 0.065), color=TW, lw=1.8, ms=11)
    a.text(X + 0.75, 0.285, r"$h_{2j}$ (own TW state)", ha="center", va="top", fontsize=9.5, color=TW)
    why(a, X + 0.75, 0.76, "balance US information\nagainst own TW state", fs=9.5)
    a.text(X + 0.48, 0.135, r"$\hat h_{1j} = \gamma_j\,\bar h_1 + \alpha_j\,h_{1,p(j)} + \sum_i B_{ij}\,(h_{1i}-\bar h_1)$",
           ha="center", va="center", fontsize=10.5, color=INK)
    a.text(X + 0.48, 0.05, r"$h_{f,j} = g_j \odot \hat h_{1j} + (1-g_j) \odot h_{2j}$",
           ha="center", va="center", fontsize=10.5, color=INK)

    # ── Phase 3：同一個預測頭 → ŷ；三項訓練目標；以驗證 IC 選模型
    Z = P3[0]
    arrow(a, (X + 0.81, y2), (Z + 0.025, y2), color=INK, lw=1.8, ms=11, z=5)
    a.text(X + 0.885, y2 + 0.015, "$h_{f,j}$", ha="center", va="bottom", fontsize=11, color=INK)
    hy = [0.73, 0.665, 0.60, 0.495]
    for y in hy:
        node(a, (Z + 0.045, y), TW, r=0.015)
        arrow(a, (Z + 0.062, y), (Z + 0.12, 0.615 + (y - 0.615) * 0.3), color=MUTED, lw=1.1, ms=9)
    a.text(Z + 0.045, 0.548, "⋮", ha="center", va="center", fontsize=12, color=TW)
    a.text(Z + 0.045, 0.775, "50 stocks", ha="center", va="bottom", fontsize=8.5, color=TW)
    box(a, Z + 0.12, 0.555, 0.17, 0.12, "one head,\nsame weights", fs=10)
    for y, v in zip(hy, [0.09, 0.05, 0.02, -0.03]):
        arrow(a, (Z + 0.29, 0.615 + (y - 0.615) * 0.3), (Z + 0.38, y), color=MUTED, lw=1.1, ms=9)
        a.barh(y, v, left=Z + 0.43, height=0.038, color=TW_L, edgecolor=TW, lw=0.8, zorder=2)
    a.plot([Z + 0.43, Z + 0.43], [0.47, 0.76], color=INK, lw=0.8)
    a.text(Z + 0.43, 0.775, r"$\hat y_j$", ha="center", va="bottom", fontsize=11, color=INK)
    why(a, Z + 0.03, 0.855, "predictions comparable across the 50 stocks", ha="left", fs=9.5)
    # 訓練：三項
    x0 = Z + 0.03
    why(a, x0, 0.428, "IC uses order\nand spacing", ha="left", fs=9.5)
    a.text(x0, 0.365, "train on three terms", ha="left", va="center", fontsize=10, color=INK, fontweight="bold")
    a.plot([x0, x0 + 0.06], [0.27, 0.27], color=FAINT, lw=1)
    a.scatter([x0 + 0.03], [0.30], s=22, color=TW, zorder=4)
    a.scatter([x0 + 0.03], [0.245], s=22, fc="white", ec=INK, zorder=4)
    arrow(a, (x0 + 0.03, 0.29), (x0 + 0.03, 0.258), color=INK, lw=1.0, ms=7)
    a.text(x0 + 0.08, 0.27, "MSE: close to y", ha="left", va="center", fontsize=9, color=INK)
    a.plot([x0 + 0.035, x0 + 0.035], [0.125, 0.215], color=INK, lw=0.8)
    a.scatter([x0 + 0.035], [0.185], s=22, fc="white", ec=TW, zorder=4)
    a.scatter([x0 + 0.035], [0.145], s=22, color=TW, zorder=4)
    a.text(x0 + 0.05, 0.185, "v", ha="left", va="center", fontsize=8, color=INK)
    a.text(x0 + 0.05, 0.145, "u", ha="left", va="center", fontsize=8, color=INK)
    arrow(a, (x0 + 0.015, 0.14), (x0 + 0.015, 0.21), color=C2, lw=1.2, ms=8)
    a.text(x0 + 0.08, 0.168, "RankNet: if $y_u > y_v$,\npush $\\hat y_u$ above $\\hat y_v$", ha="left",
           va="center", fontsize=9, color=INK, linespacing=1.25)
    gx = np.linspace(-1, 1, 40)
    a.plot(x0 + 0.03 + 0.03 * gx, 0.03 + 0.035 * np.exp(-gx ** 2 / 0.30), color=INK, lw=1.1)
    a.plot(x0 + 0.03 + 0.03 * gx, 0.03 + 0.06 * np.exp(-gx ** 2 / 0.06), color=TW, lw=1.1, ls="--")
    arrow(a, (x0 + 0.038, 0.06), (x0 + 0.058, 0.06), color=C2, lw=1.0, ms=7)
    arrow(a, (x0 + 0.022, 0.06), (x0 + 0.002, 0.06), color=C2, lw=1.0, ms=7)
    a.plot([x0, x0 + 0.06], [0.03, 0.03], color=FAINT, lw=1)
    a.text(x0 + 0.08, 0.055, "variance: widen $\\hat y$\nto the spread of y", ha="left", va="center", fontsize=9,
           color=INK, linespacing=1.25)
    # 選模型
    ep = np.arange(1, 31)
    ic = 0.06 + 0.05 * (1 - np.exp(-ep / 6)) - 0.0009 * np.maximum(ep - 14, 0) ** 1.3 + 0.004 * np.sin(ep * 1.7)
    best = int(np.argmax(ic))
    sx = lambda e: Z + 0.475 + 0.18 * (e - 1) / 29
    sy = lambda v: 0.08 + 0.20 * (v - 0.05) / 0.07
    a.plot([sx(1), sx(30)], [0.06, 0.06], color=INK, lw=0.8)
    a.plot([sx(1), sx(1)], [0.06, 0.31], color=INK, lw=0.8)
    a.plot(sx(ep), sy(ic), color=US, lw=1.4)
    a.scatter([sx(ep[best])], [sy(ic[best])], s=70, marker="*", color=C2, zorder=5)
    a.text(sx(ep[best]), sy(ic[best]) + 0.03, "keep", ha="center", va="bottom", fontsize=9, color=C2,
           fontweight="bold")
    a.text(sx(15.5), 0.045, "epoch", ha="center", va="top", fontsize=8.5, color=MUTED)
    a.text(sx(1) - 0.015, 0.185, "validation IC", ha="center", va="center", rotation=90, fontsize=8.5, color=MUTED)
    a.text(sx(15.5), 0.365, "select the model", ha="center", va="center", fontsize=10, color=INK, fontweight="bold")
    why(a, sx(15.5), 0.428, "same as\nthe objective", fs=9.5)
    base.save(fig, "method_phases_concept", out)


# ═════════════════════════════════════════════════════════════ 完整範例：三條路徑
def _paths(ax, D, focus, gap=2.3, xmax=10.0):
    tw = {r["code"]: r for r in D["tw"]}
    for k, c in enumerate(focus):
        r = tw[c]
        y0 = -k * gap
        pts = [(0.0, 0.0)]
        for key in ("t2", "t1", "t3"):            # ① common factor（沿 h̄₁）→ ② ADR → ③ residual
            par, orth = r["par"][key]
            pts.append((pts[-1][0] + par, pts[-1][1] + orth))
        ax.plot([0, xmax], [y0, y0], color=FAINT, lw=0.9, zorder=0)
        for i, (key, col) in enumerate((("t2", C2), ("t1", C1), ("t3", C3))):
            if r[f"{key}_norm"] > 1e-6:
                ax.add_patch(FancyArrowPatch((pts[i][0], y0 + pts[i][1]), (pts[i + 1][0], y0 + pts[i + 1][1]),
                                             arrowstyle="-|>", mutation_scale=14, color=col, lw=2.8, zorder=3,
                                             shrinkA=0, shrinkB=0))
        for i, (key, col, sym) in enumerate((("t2", C2, "①"), ("t1", C1, "②"))):
            if r[f"{key}_norm"] > 1e-6:
                (sx, sy), (ex, ey) = pts[i], pts[i + 1]
                if r[f"{key}_norm"] < 1.0:
                    ax.text(ex + 0.05, y0 - 0.15, f"{sym} {r[f'{key}_norm']:.2f}", ha="left", va="top",
                            fontsize=11, color=col, fontweight="bold")
                else:
                    ax.text((sx + ex) / 2, y0 + (sy + ey) / 2 + 0.15, f"{sym} {r[f'{key}_norm']:.2f}",
                            ha="center", va="bottom", fontsize=11, color=col, fontweight="bold")
        ex, ey = pts[3]
        ax.text(ex + 0.2, y0 + ey, f"③ {r['t3_norm']:.2f}", ha="left", va="center", fontsize=11, color=C3,
                fontweight="bold")
        bt = ", ".join(f"{q['us']} {q['b']:+.2f}" for q in r["B_top"][:2])
        ax.text(xmax, y0 - 0.25, f"③ mostly {bt}", ha="right", va="top", fontsize=9.5, color=C3)
        adr = f"ADR {r['adr']}, α = {r['alpha']:.2f}" if r["adr"] else "no ADR"
        ax.text(-0.3, y0 + 0.25, f"{c} {EN[c]}", ha="right", va="bottom", fontsize=11.5, color=TW,
                fontweight="bold")
        ax.text(-0.3, y0 + 0.15, f"{adr}\nγ = {r['gamma']:+.2f}", ha="right", va="top", fontsize=9.5, color=INK,
                linespacing=1.3)
    ax.set_aspect("equal"); ax.axis("off")


# ═════════════════════════════════════════════════════════════ 完整範例：同一天 50 檔
def example_day(D, out: Path, tag: str) -> None:
    fig = plt.figure(figsize=(13.33, 4.6))
    ax = fig.add_axes([0.10, 0.10, 0.40, 0.72])
    _paths(ax, D, ["2330", "2882", "1301"])
    ax.set_xlim(-0.2, 10.4); ax.set_ylim(-2 * 2.3 - 0.9, 1.9)
    fig.text(0.01, 0.95, "(a) Each stock takes a different mix of the three paths", fontsize=13, fontweight="bold",
             color=INK, va="top")
    fig.text(0.01, 0.885, "→ along the common US move;  ↑ what it misses", fontsize=10, color=MUTED, va="top")

    b = fig.add_axes([0.605, 0.15, 0.15, 0.64])
    s = D["switch_ic"]
    lab = ["all three", "without ①", "without ②", "without ③", "no US"]
    val = [D["ic"], s["no_factor"], s["no_identity"], s["no_residual"], s["no_us"]]
    col = ["#8a94a3", C2, C1, C3, "#c9d1da"]
    yy = np.arange(len(val))[::-1]
    b.barh(yy, val, color=col, height=0.62)
    for y_, v in zip(yy, val):
        b.text(max(v, 0) + 0.01, y_, f"{v:+.3f}", va="center", ha="left", fontsize=10.5, color=INK,
               fontweight="bold")
    b.set_yticks(yy, lab, fontsize=10.5)
    b.axvline(0, color=INK, lw=0.8)
    b.set_xlim(-0.06, 0.40); b.tick_params(axis="x", labelsize=9)
    b.set_xlabel("IC on 9/16", fontsize=10.5, color=MUTED)
    fig.text(0.535, 0.95, "(b) Switch off one path", fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.535, 0.885, "same model, same day", fontsize=10, color=MUTED, va="top")

    order = sorted(D["tw"], key=lambda r: r["pred_rank"])
    grp = [order[k * 10:(k + 1) * 10] for k in range(5)]
    m = [100 * float(np.mean([r["y"] for r in q])) for q in grp]
    c = fig.add_axes([0.835, 0.15, 0.155, 0.64])
    x = np.arange(5)
    c.bar(x, m, color=[TW if v >= 0 else TW_L for v in m], width=0.62, edgecolor=TW, lw=1)
    c.axhline(0, color=INK, lw=0.8)
    for xi, v in zip(x, m):
        c.text(xi, v + (0.05 if v >= 0 else -0.05), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top",
               fontsize=9.5, color=INK, fontweight="bold")
    c.set_xticks(x, ["1–10", "11–20", "21–30", "31–40", "41–50"], fontsize=8.5, rotation=30)
    c.set_xlabel("stocks by predicted ŷ, high → low", fontsize=10.5, color=MUTED)
    c.set_ylabel("mean actual return (%)", fontsize=10, color=MUTED)
    c.set_ylim(-0.95, 1.05); c.tick_params(axis="y", labelsize=9)
    c.text(0.04, 0.06, f"IC = {D['ic']:.3f}\nRankIC = {D['rank_ic']:.3f}", transform=c.transAxes, ha="left",
           va="bottom", fontsize=10, color=INK, fontweight="bold", linespacing=1.35)
    fig.text(0.79, 0.95, "(c) Predicted vs. actual returns", fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.79, 0.885, "five groups of 10, actual return on 9/16", fontsize=10, color=MUTED, va="top")
    base.save(fig, f"example_day_{tag}", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2025-09-16")
    ap.add_argument("--fmt", choices=["svg", "png"], default="svg")
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures" / "method_slides"))
    a = ap.parse_args()
    base.FMT = a.fmt
    tag = a.date.replace("-", "")
    D = json.loads((ROOT / "docs" / "figures" / "data" / f"method_example_{tag}.json").read_text())
    assert D["date"] == a.date and "switch_ic" in D, "先用 method_example_extract.py 產生含 switch_ic 的 JSON"
    out = Path(a.out)
    method_logic(out)
    phases_concept(out)
    example_day(D, out, tag)


if __name__ == "__main__":
    main()
