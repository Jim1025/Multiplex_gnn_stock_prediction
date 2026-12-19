"""
gen_method_slide_figures.py — 方法章節投影片用的精簡插圖（2026-12-04）

依學長姐口試簡報的版式重做：
  concept              MAGNET concept 一頁的三個色塊（1 Encoding / 2 Coupling / 3 Scoring），每塊一張示意小圖。
                       「這個階段在做什麼」與兩點理由寫在投影片的文字框，不畫進圖裡。
  phase{1,2,3}_key_*   每個階段一張實例圖，只留最關鍵的一點（實例日 2025-09-16，SA 種子 42）：
                       Phase 1  兩個市場用同一個編碼器；接著各自加入鄰居
                       Phase 2  三條路徑在每檔台股的組合不同；當天關掉一條路徑的 IC
                       Phase 3  依 ŷ 分成五組，各組當天的平均實際報酬

數字全部讀自 scripts/method_example_extract.py 寫出的 JSON，這裡只畫圖。
完整版（各階段所有中間值）仍由 scripts/gen_method_example_figures.py 產生，可當備用頁。

用法：
    .venv/bin/python scripts/gen_method_slide_figures.py [--date 2025-09-16] [--fmt svg|png] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

# 文字轉成路徑：PowerPoint 沒有 DejaVu Sans，用 "none" 會換字型
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "svg.fonttype": "path",
                     "mathtext.fontset": "dejavusans", "axes.spines.top": False, "axes.spines.right": False})

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, FAINT = "#1f2933", "#5b6672", "#d5dae1"
US, US_L = "#2f7d4f", "#b9dcc2"
TW, TW_L = "#c2601f", "#f6cfb3"
C1, C2, C3 = "#2f7d4f", "#b45309", "#6d5bb0"   # 顏色：ADR identity 綠、common factor 褐、residual 紫；編號依簡報（先 macro）：① common factor、② ADR identity、③ residual
PANEL = [("#fbe3e4", "#ef9a9f"), ("#fff3d1", "#f2c75c"), ("#e4f2e2", "#93cc8d")]   # 學長姐的粉、黃、綠
EN = {"2330": "TSMC", "2882": "Cathay Financial", "1301": "Formosa Plastics", "3711": "ASE", "2303": "UMC",
      "3008": "Largan", "6505": "Formosa Petrochem", "1402": "Far Eastern NC", "2408": "Nanya Tech"}
FMT = "svg"


def save(fig, name: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    p = (out / name).with_suffix("." + FMT)
    fig.savefig(p, dpi=220 if FMT == "png" else None, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("寫出", p)


def arrow(ax, p0, p1, color=MUTED, lw=1.8, style="-|>", ls="-", ms=14, rad=0.0, z=3):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z))


def node(ax, xy, color, r=0.028, text=None, fs=10, tc="white", z=4, ec="white"):
    ax.add_patch(Circle(xy, r, fc=color, ec=ec, lw=1.2, zorder=z))
    if text:
        ax.text(*xy, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold", zorder=z + 1)


def box(ax, x, y, w, h, text, fc="white", ec=INK, fs=12, bold=False, lw=1.3, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.025", fc=fc, ec=ec,
                                lw=lw, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, linespacing=1.25,
            fontweight="bold" if bold else "normal", zorder=4)


# ═════════════════════════════════════════════════════════════════ concept
def _panel(fig, k, rect, noun, name):
    bg, tab = PANEL[k]
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="square,pad=0", fc=bg, ec="none", zorder=0))
    ax.add_patch(Polygon([(0, 1), (0.13, 1), (0.13, 0.86), (0, 0.80)], closed=True, fc=tab, ec="none", zorder=1))
    ax.text(0.055, 0.915, str(k + 1), ha="center", va="center", fontsize=24, color="white", fontweight="bold", zorder=2)
    ax.text(0.16, 0.915, noun, ha="left", va="center", fontsize=11.5, color=INK, fontweight="bold")
    pass  # ax.text(0.16, 0.855, name, ha="left", va="center", fontsize=10.5, color=MUTED)
    return ax


def concept(D, out: Path) -> None:
    fig = plt.figure(figsize=(13.33, 4.2))
    w, gap = 0.326, 0.011
    rects = [[i * (w + gap), 0.0, w, 1.0] for i in range(3)]

    # 1 Encoding：兩個市場 → 同一套正規化與 LSTM → 各自的圖 → 同一個 32 維空間
    a = _panel(fig, 0, rects[0], "Shared Latent Encoding (SLE)", "Phase 1 · Dual-market encoding")
    us = [(0.09, 0.66), (0.19, 0.72), (0.25, 0.62), (0.15, 0.55), (0.06, 0.53)]
    for i in range(len(us)):
        for j in range(i + 1, len(us)):
            if (i + j) % 2 == 0 or j == i + 1:
                a.plot(*np.array([us[i], us[j]]).T, color=US, lw=1.0, alpha=0.6, zorder=2)
    for p in us:
        node(a, p, US, r=0.026)
    a.text(0.155, 0.79, "US 30", ha="center", fontsize=11.5, color=US, fontweight="bold")
    a.text(0.155, 0.45, "correlation graph", ha="center", fontsize=9.5, color=MUTED)
    g1, g2 = [(0.06, 0.30), (0.14, 0.33), (0.10, 0.23)], [(0.22, 0.30), (0.26, 0.21)]
    for g in (g1, g2):
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a.plot(*np.array([g[i], g[j]]).T, color=TW, lw=1.2, alpha=0.7, zorder=2)
        for p in g:
            node(a, p, TW, r=0.026)
    a.text(0.155, 0.38, "TW 50", ha="center", fontsize=11.5, color=TW, fontweight="bold")
    a.text(0.155, 0.10, "industry groups", ha="center", fontsize=9.5, color=MUTED)
    # 三個步驟各一框，由上而下：共用正規化 → 共用 LSTM → 各市場的圖
    box(a, 0.365, 0.60, 0.28, 0.12, "shared norm", fs=10)
    box(a, 0.365, 0.41, 0.28, 0.12, "shared LSTM", fs=10)
    box(a, 0.365, 0.22, 0.28, 0.12, "graph step", fs=10)
    arrow(a, (0.505, 0.595), (0.505, 0.535))
    arrow(a, (0.505, 0.405), (0.505, 0.345))
    arrow(a, (0.29, 0.63), (0.37, 0.67))
    arrow(a, (0.29, 0.27), (0.37, 0.63))
    a.add_patch(FancyBboxPatch((0.71, 0.24), 0.25, 0.46, boxstyle="round,pad=0.006,rounding_size=0.03",
                               fc="white", ec=INK, lw=1.3, zorder=3))
    rng = np.random.default_rng(3)
    for c in (US, TW):
        pts = rng.uniform([0.74, 0.30], [0.93, 0.62], size=(9, 2))
        a.scatter(pts[:, 0], pts[:, 1], s=26, color=c, zorder=4, lw=0)
    a.text(0.835, 0.16, "one 32-d space", ha="center", fontsize=10.5, color=INK, fontweight="bold")
    arrow(a, (0.65, 0.28), (0.70, 0.40))

    # 2 Coupling：三條路徑 → ĥ₁ⱼ → 閘門與 h₂ⱼ 混合
    b = _panel(fig, 1, rects[1], "Factor-Exposure Coupling (FEC)", "Phase 2 · Factor-exposure coupling and fusion")
    xs = [0.08, 0.22, 0.40, 0.62, 0.80]
    for x in xs:
        node(b, (x, 0.70), US if x != 0.40 else "#1f5c39", r=0.03)
    b.text(0.40, 0.765, "TSM", ha="center", fontsize=10, color=INK, fontweight="bold")
    b.text(0.93, 0.70, "US", ha="center", va="center", fontsize=11.5, color=US, fontweight="bold")
    hb = (0.15, 0.47)
    for x in xs:
        b.plot([x, hb[0]], [0.70, hb[1]], color=FAINT, lw=0.9, zorder=1)
    b.add_patch(FancyBboxPatch((hb[0] - 0.05, hb[1] - 0.04), 0.10, 0.08, boxstyle="round,pad=0.004",
                               fc="white", ec=C2, lw=1.5, zorder=3))
    b.text(*hb, r"$\bar h_1$", ha="center", va="center", fontsize=13, color=C2, zorder=4)
    hh = (0.45, 0.34)
    arrow(b, (0.40, 0.67), hh, color=C1, lw=2.6)
    b.text(0.435, 0.53, "② α", ha="left", fontsize=12, color=C1, fontweight="bold")
    arrow(b, (hb[0] + 0.05, hb[1] - 0.02), hh, color=C2, lw=2.6)
    b.text(0.20, 0.37, "① γ", ha="left", fontsize=12, color=C2, fontweight="bold")
    for x in (0.62, 0.80):
        arrow(b, (x, 0.67), hh, color=C3, lw=1.8, ls=(0, (2, 2)), ms=10)
    b.text(0.68, 0.48, "③ B", ha="left", fontsize=12, color=C3, fontweight="bold")
    # 先 macro 再 micro：① 用整個美股；② ③ 都是特定美股，差在連結已知（只學權重）或未知（連結本身要學）
    for y, s, col in ((0.415, "① macro: all US stocks", C2),
                      (0.350, "② micro: own ADR, known", C1),
                      (0.285, "③ micro: others, learned", C3)):
        b.text(0.56, y, s, ha="left", va="center", fontsize=9, color=col, fontweight="bold")
    node(b, hh, INK, r=0.016)
    b.text(hh[0] - 0.03, hh[1] - 0.005, r"$\hat h_{1j}$", ha="right", va="center", fontsize=12, color=INK)
    box(b, 0.36, 0.08, 0.18, 0.12, "gate $g_j$", fs=11.5)
    arrow(b, hh, (0.45, 0.205))
    # 由左至右：台股自身 h₂ⱼ → 閘門 → 融合後 h_f,j → 台股 j
    b.text(0.14, 0.14, r"$h_{2j}$", ha="center", va="center", fontsize=12, color=TW)
    arrow(b, (0.18, 0.14), (0.355, 0.14), color=TW)
    arrow(b, (0.545, 0.14), (0.81, 0.14), color=INK)
    b.text(0.67, 0.165, r"$h_{f,j}$", ha="center", va="bottom", fontsize=11.5, color=INK)
    node(b, (0.86, 0.14), TW, r=0.045, text="j", fs=12)
    b.text(0.86, 0.055, "TW stock j", ha="center", va="center", fontsize=10, color=TW, fontweight="bold")

    # 3 Scoring：一個共用的預測頭 → 50 檔依 ŷ 排序
    c = _panel(fig, 2, rects[2], "Cross-Sectional Return Prediction (CRP)", "Phase 3 · Cross-sectional return prediction")
    box(c, 0.05, 0.46, 0.27, 0.22, "shared head\n$h_{f,j} \\to \\hat y_j$", fs=11.5)
    arrow(c, (0.33, 0.57), (0.41, 0.57))
    # 不是排名：50 檔的 ŷ 對實際 y 的散布，IC 是當天的橫截面 Pearson 相關
    yh = np.array([r["yhat"] for r in D["tw"]]); yy = np.array([r["y"] for r in D["tw"]])
    sx = lambda v: 0.46 + 0.48 * (v - yh.min()) / (yh.max() - yh.min())
    sy = lambda v: 0.14 + 0.56 * (v - yy.min()) / (yy.max() - yy.min())
    c.add_patch(FancyBboxPatch((0.44, 0.10), 0.52, 0.64, boxstyle="square,pad=0", fc="white", ec=INK, lw=0.9,
                               zorder=2))
    c.scatter(sx(yh), sy(yy), s=16, color=TW, zorder=4, lw=0)
    k, b0 = np.polyfit(yh, yy, 1)
    xl = np.array([yh.min(), yh.max()])
    c.plot(sx(xl), sy(k * xl + b0), color=INK, lw=1.4, ls=(0, (4, 2)), zorder=5)
    c.text(0.70, 0.05, "predicted ŷ (50 TW stocks)", ha="center", va="center", fontsize=9.5, color=MUTED)
    c.text(0.415, 0.42, "actual y", ha="center", va="center", rotation=90, fontsize=9.5, color=MUTED)
    c.text(0.05, 0.30, "IC(t) = corr$_j$(ŷ$_j$, y$_j$)\nPearson across the\n50 stocks, each day",
           ha="left", va="center", fontsize=10.5, color=INK, linespacing=1.3)
    save(fig, "concept", out)


# ═════════════════════════════════════════════════════════════════ Phase 1
def phase1(D, out: Path, tag: str) -> None:
    us, tw = D["us"], D["tw"]
    fig = plt.figure(figsize=(12, 4.6))
    a = fig.add_axes([0.07, 0.15, 0.34, 0.68])
    a.axvline(0, color=FAINT, lw=0.9, zorder=0)
    a.scatter([r["x_norm"] for r in tw], [r["s_norm"] for r in tw], s=34, color=TW, alpha=0.85, lw=0, label="TW (50)")
    a.scatter([r["x_norm"] for r in us], [r["s_norm"] for r in us], s=34, color=US, alpha=0.85, lw=0, label="US (30)")
    asml = next(r for r in us if r["ticker"] == "ASML")
    nan = next(r for r in tw if r["code"] == "2408")
    a.annotate(f"ASML {asml['x_raw']:+.3f}", (asml["x_norm"], asml["s_norm"]), (asml["x_norm"] - 2.9, asml["s_norm"] + 0.12),
               fontsize=11.5, color=US, fontweight="bold", arrowprops=dict(arrowstyle="-", color=US, lw=0.8))
    a.annotate(f"2408 {nan['x_raw']:+.3f}", (nan["x_norm"], nan["s_norm"]), (nan["x_norm"] - 3.6, nan["s_norm"] + 0.08),
               fontsize=11.5, color=TW, fontweight="bold", arrowprops=dict(arrowstyle="-", color=TW, lw=0.8))
    a.set_xlabel("last-day return, normalised", fontsize=12, color=MUTED)
    a.set_ylabel("length of the LSTM state", fontsize=12, color=MUTED)
    a.set_ylim(0, 1.6); a.tick_params(labelsize=10.5)
    a.legend(loc="center right", fontsize=11, frameon=False)
    a.set_title("(a) One encoder for both markets", loc="left", fontsize=14, fontweight="bold", color=INK, pad=26)
    a.text(0, 1.035, "a bigger move gives a longer state, on the same curve for US and TW",
           transform=a.transAxes, fontsize=11, color=MUTED)

    # (b) 鄰居：美股 TSM 的注意力最大三檔、台股 2330 的同產業五檔
    b = fig.add_axes([0.48, 0.06, 0.50, 0.77])
    b.set_xlim(0, 2.1); b.set_ylim(0, 1.2); b.set_aspect("equal"); b.set_anchor("N"); b.axis("off")
    tick = [r["ticker"] for r in us]
    ti = tick.index("TSM")
    att = {x["src"]: x["att"] for x in D["us_att"] if x["dst"] == ti and x["src"] != ti}
    top = sorted(att, key=lambda k: -att[k])[:3]
    cen = (0.45, 0.42)
    ang = np.deg2rad([150, 90, 30])
    for k, t in zip(top, ang):
        u = np.array([np.cos(t), np.sin(t)])
        p = (cen[0] + 0.36 * u[0], cen[1] + 0.36 * u[1])
        b.plot([p[0], cen[0]], [p[1], cen[1]], color=US, lw=1 + 30 * att[k], zorder=2, solid_capstyle="round")
        node(b, p, US, r=0.075, text=tick[k], fs=9)
        b.text(cen[0] + 0.52 * u[0], cen[1] + 0.52 * u[1], f"{att[k]:.2f}", ha="center", va="center",
               fontsize=11.5, color=US, fontweight="bold")
    node(b, cen, "#1f5c39", r=0.09, text="TSM", fs=10.5)
    b.text(cen[0], 0.12, f"US: attention over {len(att)} correlated\nneighbours (largest three shown)",
           ha="center", va="center", fontsize=11, color=INK, linespacing=1.3)
    r = next(q for q in tw if q["code"] == "2330")
    cen2 = (1.58, 0.42)
    peers = r["ind_nbrs"]
    for k, (pc, t) in enumerate(zip(peers, np.deg2rad(np.linspace(160, 20, len(peers))))):
        p = (cen2[0] + 0.40 * np.cos(t), cen2[1] + 0.40 * np.sin(t))
        b.plot([p[0], cen2[0]], [p[1], cen2[1]], color=TW, lw=1.8, zorder=2)
        node(b, p, TW_L, r=0.075, text=pc, fs=8.5, tc=INK, ec=TW)
    node(b, cen2, TW, r=0.09, text="2330", fs=10.5)
    b.text(cen2[0], 0.12, "TW: own state + mean of the\nsame-industry peers (fixed)",
           ha="center", va="center", fontsize=11, color=INK, linespacing=1.3)
    b.text(0.0, 1.17, "(b) Then each market adds its neighbours", fontsize=14, fontweight="bold", color=INK, va="top")
    save(fig, f"phase1_key_{tag}", out)


# ═════════════════════════════════════════════════════════════════ Phase 2
def phase2(D, out: Path, tag: str) -> None:
    tw = {r["code"]: r for r in D["tw"]}
    fig = plt.figure(figsize=(12, 4.6))
    ax = fig.add_axes([0.02, 0.12, 0.62, 0.70])
    focus = ["2330", "2882", "1301"]
    gap = 2.3
    for k, c in enumerate(focus):
        r = tw[c]
        y0 = -k * gap
        pts = [(0.0, 0.0)]
        for key in ("t2", "t1", "t3"):            # 先 common factor（沿 h̄₁），再 ADR，再 residual
            par, orth = r["par"][key]
            pts.append((pts[-1][0] + par, pts[-1][1] + orth))
        ax.plot([0, 10], [y0, y0], color=FAINT, lw=0.9, zorder=0)
        for i, (key, col) in enumerate((("t2", C2), ("t1", C1), ("t3", C3))):
            if r[f"{key}_norm"] > 1e-6:
                ax.add_patch(FancyArrowPatch((pts[i][0], y0 + pts[i][1]), (pts[i + 1][0], y0 + pts[i + 1][1]),
                                             arrowstyle="-|>", mutation_scale=15, color=col, lw=3, zorder=3,
                                             shrinkA=0, shrinkB=0))
        # 路徑長度：①② 標在箭頭上方，③ 標在箭頭尖端右側
        for i, (key, col, sym) in enumerate((("t2", C2, "①"), ("t1", C1, "②"))):
            if r[f"{key}_norm"] > 1e-6:
                (sx, sy), (ex, ey) = pts[i], pts[i + 1]
                if c == "1301" and key == "t2":
                    ax.text(ex + 0.05, y0 - 0.15, f"{sym} {r[f'{key}_norm']:.2f}", ha="left", va="top",
                            fontsize=12, color=col, fontweight="bold")
                else:
                    ax.text((sx + ex) / 2, y0 + (sy + ey) / 2 + 0.15, f"{sym} {r[f'{key}_norm']:.2f}",
                            ha="center", va="bottom", fontsize=12, color=col, fontweight="bold")
        ex, ey = pts[3]
        ax.text(ex + 0.2, y0 + ey, f"③ {r['t3_norm']:.2f}", ha="left", va="center", fontsize=12, color=C3,
                fontweight="bold")
        bt = ", ".join(f"{q['us']} {q['b']:+.2f}" for q in r["B_top"][:2])
        ax.text(10, y0 - 0.25, f"③ mostly {bt}", ha="right", va="top", fontsize=10.5, color=C3)
        adr = f"ADR {r['adr']}, α = {r['alpha']:.2f}" if r["adr"] else "no ADR"
        ax.text(-0.3, y0 + 0.25, f"{c} {EN[c]}", ha="right", va="bottom", fontsize=12.5, color=TW, fontweight="bold")
        ax.text(-0.3, y0 + 0.15, f"{adr}\nγ = {r['gamma']:+.2f}", ha="right", va="top", fontsize=10.5, color=INK,
                linespacing=1.3)
    ax.set_xlim(-4.2, 10.4); ax.set_ylim(-2 * gap - 0.9, 2.1)
    ax.set_aspect("equal"); ax.axis("off")
    ax.text(-4.2, 2.1, "(a) What each TW stock receives from the US", fontsize=14, fontweight="bold", color=INK,
            va="top")
    ax.text(-4.2, 1.5, "→ along the common US direction;  ↑ what the common factor misses", fontsize=11,
            color=MUTED, va="top")

    b = fig.add_axes([0.72, 0.15, 0.26, 0.62])
    s = D["switch_ic"]
    lab = ["all three", "without ①", "without ②", "without ③", "no US"]
    val = [D["ic"], s["no_factor"], s["no_identity"], s["no_residual"], s["no_us"]]
    col = ["#8a94a3", C2, C1, C3, "#c9d1da"]
    yy = np.arange(len(val))[::-1]
    b.barh(yy, val, color=col, height=0.62)
    for y_, v in zip(yy, val):                      # 數值一律寫在零線右側，負值也不壓到左邊的標籤
        b.text(max(v, 0) + 0.008, y_, f"{v:+.3f}", va="center", ha="left", fontsize=11.5, color=INK,
               fontweight="bold")
    b.set_yticks(yy, lab, fontsize=11.5)
    b.axvline(0, color=INK, lw=0.8)
    b.set_xlim(-0.09, 0.37); b.tick_params(axis="x", labelsize=10)
    b.set_xlabel("IC on this day", fontsize=11.5, color=MUTED)
    b.set_title("(b) Switch off one path (same model)", loc="left", fontsize=14, fontweight="bold", color=INK,
                pad=10, x=-0.35)
    save(fig, f"phase2_key_{tag}", out)


# ═════════════════════════════════════════════════════════════════ Phase 3
def phase3(D, out: Path, tag: str) -> None:
    order = sorted(D["tw"], key=lambda r: r["pred_rank"])
    grp = [order[k * 10:(k + 1) * 10] for k in range(5)]
    m = [100 * float(np.mean([r["y"] for r in g])) for g in grp]
    fig = plt.figure(figsize=(7.2, 4.6))
    a = fig.add_axes([0.13, 0.17, 0.84, 0.62])
    x = np.arange(5)
    a.bar(x, m, color=[TW if v >= 0 else TW_L for v in m], width=0.62, edgecolor=TW, lw=1)
    a.axhline(0, color=INK, lw=0.8)
    for xi, v in zip(x, m):
        a.text(xi, v + (0.05 if v >= 0 else -0.05), f"{v:+.2f}%", ha="center", va="bottom" if v >= 0 else "top",
               fontsize=12, color=INK, fontweight="bold")
    a.set_xticks(x, ["1–10", "11–20", "21–30", "31–40", "41–50"], fontsize=11.5)
    a.set_xlabel("rank by ŷ", fontsize=12, color=MUTED)
    a.set_ylabel("mean actual return", fontsize=12, color=MUTED)
    a.set_ylim(-0.95, 1.05); a.tick_params(axis="y", labelsize=10.5)
    a.text(0.98, 0.96, f"IC = {D['ic']:.3f}\nRankIC = {D['rank_ic']:.3f}", transform=a.transAxes, ha="right",
           va="top", fontsize=12.5, color=INK, fontweight="bold", linespacing=1.4)
    top3 = ", ".join(r["code"] for r in order[:3])
    a.text(0.02, 0.06, f"top 3 by ŷ: {top3}", transform=a.transAxes, fontsize=10.5, color=MUTED)
    a.set_title("Rank the 50 TW stocks by ŷ, then check the day's returns", loc="left", fontsize=14,
                fontweight="bold", color=INK, pad=24, x=-0.11)
    a.text(-0.11, 1.05, "five groups of 10 stocks, ordered by predicted return", transform=a.transAxes,
           fontsize=11, color=MUTED)
    save(fig, f"phase3_key_{tag}", out)


def main() -> None:
    global FMT
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2025-09-16")
    ap.add_argument("--fmt", choices=["svg", "png"], default="svg")
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures" / "method_slides"))
    a = ap.parse_args()
    FMT = a.fmt
    tag = a.date.replace("-", "")
    D = json.loads((ROOT / "docs" / "figures" / "data" / f"method_example_{tag}.json").read_text())
    assert D["date"] == a.date and "switch_ic" in D, "先用 method_example_extract.py 產生含 switch_ic 的 JSON"
    out = Path(a.out)
    concept(D, out)
    phase1(D, out, tag)
    phase2(D, out, tag)
    phase3(D, out, tag)


if __name__ == "__main__":
    main()
