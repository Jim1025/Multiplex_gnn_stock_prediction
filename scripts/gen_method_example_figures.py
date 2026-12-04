"""
gen_method_example_figures.py — 方法章節的實例插圖：三個階段各一張（SA 種子 42，第一折）

所有數字都讀自 scripts/method_example_extract.py 寫出的 JSON（模型實際前向的中間值），
這裡不重新計算模型，只畫圖。實例日預設 2025-09-16（2026-12-03 起；4/10 的問題見 extract 的檔頭），
--date 2025-04-10 仍可重畫舊版。日期相關的文字、標籤位置與座標範圍放在 PRESETS。

  phase1_<YYYYMMDD>   輸入 → (a) 共用 LSTM → (b) 美股相關係數圖 + GATv2 / (c) 台股同產業卷積 → (d) 型別投影
  phase2_<YYYYMMDD>   (e) 美股共同因子 h̄₁ → (f) 三條路徑頭尾相接（① ADR identity、② common factor、
                      ③ residual coupling）→ (g) 閘門融合
  phase3_<YYYYMMDD>   (h) 預測頭（(i) 訓練目標另框）→ ŷ 與實際報酬 → 依 ŷ 排序

面板用字母 (a)–(i)，圈號 ①②③ 只留給三條路徑，避免同一張圖兩套編號。

(f) 的座標：橫軸是沿 h̄₁ 方向的分量，縱軸是垂直於 h̄₁ 的分量。② 永遠在橫軸上；① ③ 有多少垂直分量
取決於當天美股各檔狀態差多少（4/10 幾乎同向，9/16 差很多）。各箭頭標的是向量的真實長度。

用法：
    .venv/bin/python scripts/gen_method_example_figures.py [--date 2025-09-16] [--fmt svg|png] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

# 文字轉成路徑：這台機器與 PowerPoint 都沒有 DejaVu Sans，用 "none" 會換字型、版面跑掉（qlmanage 實測）
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "svg.fonttype": "path",
                     "mathtext.fontset": "dejavusans", "axes.spines.top": False, "axes.spines.right": False})

ROOT = Path(__file__).resolve().parents[1]

INK, MUTED, FAINT, ARROW = "#1f2933", "#5b6672", "#d5dae1", "#7d8a99"
US, US_L = "#2f7d4f", "#b9dcc2"          # 美股：架構圖 v7 跨層小圖的綠
TW, TW_L = "#c2601f", "#f6cfb3"          # 台股：同一張圖的橘
C1, C2, C3 = "#2f7d4f", "#b45309", "#6d5bb0"   # ① ADR identity、② common factor、③ residual coupling
EN_NAME = {"2330": "TSMC", "2454": "MediaTek", "2882": "Cathay Financial", "2412": "Chunghwa Telecom",
           "3711": "ASE", "2303": "UMC", "2409": "AUO", "1301": "Formosa Plastics", "4938": "Pegatron",
           "2317": "Hon Hai", "2408": "Nanya Tech", "3008": "Largan", "6505": "Formosa Petrochem",
           "1402": "Far Eastern New Century"}
SHORT = {"2412": "Chunghwa Tel.", "2882": "Cathay Fin.", "1301": "Formosa Plas.", "6505": "Formosa Petro.",
         "1402": "Far Eastern NC"}
FMT = "svg"

# 日期相關的設定。座標都是各面板的資料座標；文字只寫在這裡，數字一律從 JSON 讀。
PRESETS = {
    "2025-04-10": dict(
        focus=["2330", "2454", "2882", "2412"],
        us_bar_focus={"TSM", "NVDA"}, bar_ylim=(-0.125, 0.225),
        us_sub="US closed after the tariff pause: all 30 up",
        tw_sub="TW closed before the news: mostly down",
        s_ylim=(0, 2.35), s_us_labels={"NVDA": (-0.6, 0.1), "TSM": (-0.6, 0.2)},
        s_tw_labels={"2330": (-7.6, 0.08, "abs", "left")},
        tw_hot={"2330", "2882", "2412"},
        tw_lab={"2330": (0.22, 0.0, "left", "center"), "2454": (0.0, -0.22, "center", "top"),
                "2882": (0.0, -0.22, "center", "top"), "2412": (0.25, 0.0, "left", "center")},
        p2_lab={"2330": dict(t1="above", t2="above", t3="right", hh="above"),
                "2454": dict(t2="above", t3="right", hh="above"),
                "2882": dict(t2="above", t3="below", hh="right"),
                "2412": dict(t1="below", t2="start", t3="left", hh="left")},
        p2_ytop=1.5,
        gate_lab={"2330": (8.4, 0.76, "center"), "2412": (4.2, 0.80, "center"),
                  "2882": (3.4, 0.33, "left"), "2454": (0.6, 0.22, "left")},
        p3_lab={"2454": (-0.022, 0.106, "right"), "2882": (0.04, 0.114, "center"),
                "3711": (0.10, 0.106, "center"), "2330": (0.207, 0.114, "right"), "2412": (0.16, 0.03, "center")},
        p3_xlim=(-0.065, 0.215), p3_ylim=(-0.005, 0.124), p3_score=(0.03, 0.10),
        p3_extra=["2882", "2454"],
        miss="Miss: 2412 is ranked 2 through its ADR CHT but closed lowest.\n"
             "Defensive stocks lagged on the rebound; the model missed it.",
    ),
    "2025-09-16": dict(
        focus=["2330", "2454", "2882", "1301"],
        us_bar_focus={"ASML", "TSM"}, bar_ylim=(-0.05, 0.13),
        us_sub="A mixed night: 22 of 30 up, ASML led",
        tw_sub="TW on 9/15: flat, 12 of 50 up",
        s_ylim=(0, 1.62), s_us_labels={"ASML": (-0.5, 0.17)},
        s_tw_labels={"2408": (-0.5, 0.13, "rel", "right"), "2330": (0.55, 0.62, "rel", "left")},
        tw_hot={"2330", "2882", "1301"},
        tw_lab={"2330": (0.22, 0.0, "left", "center"), "2454": (0.0, -0.22, "center", "top"),
                "2882": (0.0, -0.22, "center", "top"), "1301": (-0.22, 0.0, "right", "center")},
        p2_lab={"2330": dict(t1="above", t2="above", t3="right", hh="above"),
                "2454": dict(t2="above", t3="right", hh="above"),
                "2882": dict(t2="above", t3="right", hh="above"),
                "1301": dict(t2="below", t3="tipright", hh="left")},
        p2_ytop=1.8,
        gate_lab={"2330": (8.4, 0.76, "center"), "2454": (0.5, 0.84, "left"),
                  "2882": (3.6, 0.30, "left"), "1301": (0.4, 0.20, "left")},
        p3_lab={"3711": (0.114, -0.008, "right"), "2330": (0.094, 0.048, "center"),
                "2303": (0.072, -0.022, "center"), "2408": (0.025, 0.098, "center"),
                "2454": (0.052, 0.052, "center"), "3008": (-0.083, 0.012, "left")},
        p3_xlim=(-0.098, 0.118), p3_ylim=(-0.03, 0.106), p3_score=(0.03, 0.72),
        p3_extra=["2454", "2408"],
        miss="Misses: 2303 and 2317 (ŷ ranks 3 and 5) finished 25th and 28th;\n"
             "2408 rose most (+0.092) but was ranked 15.",
    ),
}
P: dict = {}


def md(d: str) -> str:
    t = pd.Timestamp(d)
    return f"{t.month}/{t.day}"


def last_before(csv: Path, date: str) -> str:
    idx = pd.read_csv(csv, usecols=[0], index_col=0, parse_dates=True).index
    return str(idx[idx < pd.Timestamp(date)].max().date())


def head(ax, title: str, sub: str | None = None, pad: float = 5) -> None:
    """面板標題（粗體）與說明，以點為單位往上疊，不受軸高度影響。"""
    h = 0.0
    if sub:
        ax.annotate(sub, (0, 1), xycoords="axes fraction", xytext=(0, pad), textcoords="offset points",
                    fontsize=10.5, color=MUTED, va="bottom", ha="left", linespacing=1.3)
        h = (sub.count("\n") + 1) * 13.6 + (3 if "$" in sub else 0) + (9 if "\\sum" in sub else 0) + 3
    ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(0, pad + h), textcoords="offset points",
                fontsize=13.5, fontweight="bold", color=INK, va="bottom", ha="left")


def farrow(fig, p0, p1, label=None, below=False, color=ARROW, lw=1.8):
    fig.add_artist(FancyArrowPatch(p0, p1, transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=16, color=color, lw=lw))
    if label:
        mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        fig.text(mx, my + (-0.014 if below else 0.014), label, ha="center", va="top" if below else "bottom",
                 fontsize=10, color=MUTED, style="italic")


def title(fig, main: str, sub: str) -> None:
    fig.text(0.012, 0.978, main, fontsize=18, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.935, sub, fontsize=12, color=MUTED, va="top")


def save(fig, name: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    p = (out / name).with_suffix("." + FMT)
    fig.savefig(p, dpi=200 if FMT == "png" else None, facecolor="white")
    plt.close(fig)
    print("寫出", p)


def arrow(ax, p0, p1, color, lw=2.6):
    ln = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=min(15, 5 + 14 * ln),
                                 color=color, lw=lw, zorder=3, shrinkA=0, shrinkB=0))


# ═════════════════════════════════════════════════════════════════ Phase 1
def _bars(ax, vals, labels, color, light, focus, ylim, ylabel):
    o = np.argsort(-np.asarray(vals))
    v = np.asarray(vals)[o]
    lab = [labels[i] for i in o]
    ax.bar(np.arange(len(v)), v, color=[color if lb in focus else light for lb in lab], width=0.82)
    ax.axhline(0, color=INK, lw=0.8)
    m = float(np.mean(vals))
    ax.axhline(m, color=color, lw=1.1, ls=(0, (4, 3)))
    span = ylim[1] - ylim[0]
    if m > 0:
        ax.text(len(v) - 0.5, m + 0.011 * span, f"mean {m:+.3f}", ha="right", va="bottom", fontsize=10,
                color=color, fontweight="bold")
    else:
        ax.text(-0.5, m - 0.011 * span, f"mean {m:+.3f}", ha="left", va="top", fontsize=10, color=color,
                fontweight="bold")
    for k, lb in enumerate(lab):
        if lb in focus:                                   # 標籤一律寫在零線上方的空白處
            ax.text(k, max(v[k], 0) + 0.017 * span, lb, rotation=90, ha="center", va="bottom", fontsize=9.5,
                    color=INK, fontweight="bold")
    ax.set_xlim(-0.8, len(v) - 0.2)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.tick_params(labelsize=9.5)
    ax.set_ylabel(ylabel, fontsize=10.5, color=MUTED)


def _us_graph(ax, D):
    us = D["us"]
    tick = [r["ticker"] for r in us]
    n = len(tick)
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    pos = np.c_[np.cos(ang), np.sin(ang)]
    ti = tick.index("TSM")
    pairs = {(min(e["src"], e["dst"]), max(e["src"], e["dst"])) for e in D["us_edges"]}
    for a, b in pairs:
        if ti not in (a, b):
            ax.plot(*pos[[a, b]].T, color="#aab4c0", lw=0.45, alpha=0.35, zorder=1)
    att = {a["src"]: a["att"] for a in D["us_att"] if a["dst"] == ti and a["src"] != ti}
    top = sorted(att, key=lambda k: -att[k])[:3]
    for s, w in att.items():
        ax.plot(*pos[[s, ti]].T, color=US, lw=0.6 + 22 * w, alpha=0.85, zorder=2, solid_capstyle="round")
    for i in range(n):
        big = i == ti
        ax.scatter(*pos[i], s=150 if big else 46, color=US if (big or i in att) else "#c9d1da",
                   edgecolor="white", lw=1, zorder=3)
        ha = "left" if pos[i, 0] > 0.15 else ("right" if pos[i, 0] < -0.15 else "center")
        s = tick[i] + (f" ({us[i]['in_deg']} nbrs)" if tick[i] == "CHT" else "")
        ax.text(1.16 * pos[i, 0], 1.16 * pos[i, 1], s, ha=ha, va="center", fontsize=10 if big else 8.6,
                color=INK if (big or i in top) else MUTED, fontweight="bold" if (big or i in top) else "normal")
    ax.set_xlim(-1.62, 1.62); ax.set_ylim(-1.25, 1.27); ax.set_aspect("equal"); ax.axis("off")
    ax.set_anchor("NW")
    return att, top


def _ring(c, r, k, start=90):
    a = np.deg2rad(start + 360 * np.arange(k) / k)
    return [(c[0] + r * np.cos(t), c[1] + r * np.sin(t)) for t in a]


def _tw_graph(ax, D):
    tw = D["tw"]
    groups: dict[str, list[str]] = {}
    for r in tw:
        groups.setdefault(r["industry"], []).append(r["code"])
    first = {"金融保險業": "2882", "半導體業": "2330"}
    order = {"半導體業": ["2330", "2303", "2408", "3711", "2454", "8150"]}   # 2454 放在左下的頂點
    spec = {"金融保險業": ((1.6, 2.85), 1.3, 270), "半導體業": ((5.1, 3.05), 0.9, 0),
            "電腦及週邊設備業": ((9.6, 3.2), 0.62, 90), "通信網路業": ((5.1, 0.72), 0.55, 90),
            "塑膠工業": ((8.3, 1.25), 0.4, 90), "其他電子業": ((9.6, 1.25), 0.4, 90),
            "光電業": ((10.7, 1.25), 0.4, 90), "水泥工業": ((0.95, 0.55), 0.35, 0),
            "電子零組件業": ((2.75, 0.55), 0.35, 0)}
    pos: dict[str, tuple[float, float]] = {}
    for g, (c, r, st) in spec.items():
        mem = order.get(g) or ([first[g]] + [m for m in groups[g] if m != first[g]] if g in first else groups[g])
        assert sorted(mem) == sorted(groups[g])
        for m, p in zip(mem, _ring(c, r, len(mem), st)):
            pos[m] = p
    singles = [m for g, mem in groups.items() if g not in spec for m in mem]
    for k, m in enumerate(singles):
        pos[m] = (0.3 + 0.42 * k, -0.4)
    hot = P["tw_hot"]
    for g, mem in groups.items():
        for i, a in enumerate(mem):
            for b in mem[i + 1:]:
                h = a in hot or b in hot
                ax.plot(*np.array([pos[a], pos[b]]).T, color=TW if h else "#e2c7b3",
                        lw=1.5 if h else 0.6, alpha=0.9 if h else 0.8, zorder=1)
    for m, p in pos.items():
        f = m in P["focus"]
        ax.scatter(*p, s=120 if f else 34, color=TW if f else "#e7b48f", edgecolor="white", lw=0.9, zorder=3)
    nb = {r["code"]: r["n_ind_nbrs"] for r in tw}
    for m, (dx, dy, ha, va) in P["tw_lab"].items():
        ax.text(pos[m][0] + dx, pos[m][1] + dy, f"{m} ({nb[m]})", fontsize=10, fontweight="bold", color=INK,
                ha=ha, va=va, zorder=4)
    for x, y, s, ha, bold in ((-0.1, 4.38, "Finance (14)", "left", True),
                              (5.5, 4.22, "Semiconductors (6)", "center", True),
                              (9.6, 4.05, "Computers (5)", "center", False),
                              (5.1, 0.2, "Telecom (3)", "center", True),
                              (8.3, 0.62, "Plastics", "center", "1301" in P["focus"]),
                              (9.6, 1.92, "Other elec.", "center", False),
                              (10.7, 0.62, "Opto", "center", False), (0.95, 0.15, "Cement", "center", False),
                              (2.75, 0.15, "Elec. parts", "center", False)):
        ax.text(x, y, s, ha=ha, va="center", fontsize=9.5 if bold else 8.3, color=MUTED,
                fontweight="bold" if bold else "normal")
    ax.text(-0.05, -0.68, f"{len(singles)} stocks with no same-industry peer use the self term only",
            fontsize=9, color=MUTED, ha="left", va="top")
    ax.set_xlim(-0.2, 11.2); ax.set_ylim(-1.05, 4.6); ax.set_aspect("equal"); ax.axis("off")
    ax.set_anchor("NW")


def _proj(ax, before, after, color, light, out_label):
    rng = np.random.default_rng(0)
    jit = rng.uniform(-0.07, 0.07, len(before))
    for b, a, j in zip(before, after, jit):
        ax.plot([0 + j, 1 + j], [b, a], color=light, lw=0.8, zorder=1)
    ax.scatter(0 + jit, before, s=18, color=color, alpha=0.75, zorder=2, lw=0)
    ax.scatter(1 + jit, after, s=18, color=color, alpha=0.75, zorder=2, lw=0)
    ax.text(-0.14, float(np.mean([min(before), max(before)])), f"{min(before):.1f}–{max(before):.1f}",
            va="center", ha="right", fontsize=10, color=color)
    ax.text(1.14, float(np.mean(after)), f"≈ {np.mean(after):.1f}", va="center", ha="left", fontsize=11,
            color=color, fontweight="bold")
    ax.set_xlim(-0.75, 1.75); ax.set_ylim(0, 7.2)
    ax.set_xticks([0, 1], ["layer\noutput", out_label], fontsize=9.5)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)


def phase1(D, out: Path, tag: str) -> None:
    us, tw = D["us"], D["tw"]
    us_d, tw_d = md(D["us_date"]), md(D["tw_prev"])
    inp = f"{us_d}" if us_d == tw_d else f"US {us_d}, TW {tw_d}"
    fig = plt.figure(figsize=(16, 8.6))
    title(fig, "Phase 1 — Dual-market encoding",
          f"Worked example: {D['date']}, ranking the 50 TW stocks before the 09:00 Taipei open. "
          f"Input = each stock's log return on {inp} (T = 1, F = 1).")
    for y, s, c in ((0.655, "US layer · 30 stocks", US), (0.235, "TW layer · 50 stocks", TW)):
        fig.text(0.013, y, s, fontsize=12.5, fontweight="bold", color=c, va="center", ha="center", rotation=90)

    yl = P["bar_ylim"]
    a1 = fig.add_axes([0.072, 0.53, 0.19, 0.25])
    _bars(a1, [r["x_raw"] for r in us], [r["ticker"] for r in us], US, US_L, P["us_bar_focus"], yl,
          f"log return on {us_d}")
    head(a1, "Input x", P["us_sub"])
    a2 = fig.add_axes([0.072, 0.11, 0.19, 0.25])
    _bars(a2, [r["x_raw"] for r in tw], [r["code"] for r in tw], TW, TW_L, set(P["focus"]), yl,
          f"log return on {tw_d}")
    head(a2, "Input x", P["tw_sub"])

    # (a) 共用 LSTM：兩個市場畫在同一張散布圖
    b = fig.add_axes([0.375, 0.17, 0.14, 0.53])
    b.axvline(0, color=FAINT, lw=0.9, zorder=0)
    b.scatter([r["x_norm"] for r in tw], [r["s_norm"] for r in tw], s=26, color=TW, alpha=0.8, lw=0, label="TW (50)")
    b.scatter([r["x_norm"] for r in us], [r["s_norm"] for r in us], s=26, color=US, alpha=0.8, lw=0, label="US (30)")
    for t, (dx, dy) in P["s_us_labels"].items():
        r = next(q for q in us if q["ticker"] == t)
        b.annotate(f"{t}  {r['s_norm']:.2f}", (r["x_norm"], r["s_norm"]), (r["x_norm"] + dx, r["s_norm"] + dy),
                   fontsize=9.5, ha="right", color=US, fontweight="bold",
                   arrowprops=dict(arrowstyle="-", color=US, lw=0.7))
    for c, (tx, ty, mode, ha) in P["s_tw_labels"].items():
        r = next(q for q in tw if q["code"] == c)
        xy = (tx, ty) if mode == "abs" else (r["x_norm"] + tx, r["s_norm"] + ty)
        b.annotate(f"{c}  {r['s_norm']:.2f}", (r["x_norm"], r["s_norm"]), xy, fontsize=9.5, color=TW,
                   fontweight="bold", ha=ha, va="center", arrowprops=dict(arrowstyle="-", color=TW, lw=0.7))
    b.text(0.03, 0.98, "T = 1: one return\n→ a 64-d state.\nBigger move,\nlonger state.",
           transform=b.transAxes, fontsize=9.8, color=INK, va="top", linespacing=1.35)
    b.set_xlabel("normalized input  $z = \\mathrm{BN}_F(x)$", fontsize=10.5, color=MUTED)
    b.set_ylabel("|s|, length of the LSTM state", fontsize=10.5, color=MUTED)
    b.set_ylim(*P["s_ylim"]); b.tick_params(labelsize=9.5)
    b.legend(loc="lower right", fontsize=9.5, frameon=False, handletextpad=0.2)
    head(b, "(a) Shared LSTM  1 → 64", "same weights and BN statistics\nfor both markets")

    # (b) 美股相關係數圖 + GATv2
    c1 = fig.add_axes([0.578, 0.475, 0.235, 0.31])
    att, top = _us_graph(c1, D)
    tick = [q["ticker"] for q in us]
    head(c1, "(b) US correlation graph + GATv2",
         f"|ρ| > 0.3 over the 60 days to {us_d}: {len(D['us_edges'])} directed edges\n"
         f"line width = attention into TSM ({len(att)} neighbours)\n"
         "largest: " + ", ".join(f"{tick[k]} {att[k]:.3f}" for k in top))
    # (c) 台股同產業關係卷積
    c2 = fig.add_axes([0.578, 0.04, 0.235, 0.30])
    _tw_graph(c2, D)
    head(c2, "(c) TW same-industry relational conv",
         "$\\mathrm{out}_j = W_0\\, s_j + W_s \\cdot \\mathrm{mean}_{k \\in \\mathcal{N}_s(j)}\\, s_k$\n"
         "260 directed edges, fixed;  (n) = number of peers")

    # (d) 型別投影 + LayerNorm
    d1 = fig.add_axes([0.862, 0.53, 0.118, 0.25])
    _proj(d1, [r["g_norm"] for r in us], [r["h1_norm"] for r in us], US, US_L, "$h_1$, 30 × 32\n→ Phase 2")
    head(d1, "(d) Type projection", "64 → 32, then LayerNorm\ny = vector length")
    d2 = fig.add_axes([0.862, 0.11, 0.118, 0.25])
    _proj(d2, [r["g_norm"] for r in tw], [r["h2_norm"] for r in tw], TW, TW_L, "$h_2$, 50 × 32\n→ Phase 2")
    head(d2, "(d) Type projection", "64 → 32, then LayerNorm\ny = vector length")
    ln = np.mean([r["h1_norm"] for r in us] + [r["h2_norm"] for r in tw])
    fig.text(0.862, 0.012, f"All lengths end near {ln:.1f}: later\nsteps compare entries, not size.",
             fontsize=9.5, color=INK, va="bottom", linespacing=1.3)

    farrow(fig, (0.268, 0.655), (0.33, 0.655), "30 × 1")
    farrow(fig, (0.268, 0.235), (0.33, 0.235), "50 × 1", below=True)
    farrow(fig, (0.522, 0.60), (0.57, 0.64), "30 × 64")
    farrow(fig, (0.522, 0.30), (0.57, 0.24), "50 × 64", below=True)
    farrow(fig, (0.818, 0.655), (0.848, 0.655))
    farrow(fig, (0.818, 0.235), (0.848, 0.235))
    save(fig, f"phase1_{tag}", out)


# ═════════════════════════════════════════════════════════════════ Phase 2
def phase2(D, out: Path, tag: str) -> None:
    tw = {r["code"]: r for r in D["tw"]}
    us = D["us"]
    fig = plt.figure(figsize=(16, 8.6))
    title(fig, "Phase 2 — Factor-exposure coupling and fusion",
          f"Same day ({D['date']}). Each TW stock j gets a US state "
          "$\\hat h_{1j}$ = ① ADR identity + ② common factor + ③ residual coupling; "
          "a gate then mixes it with $h_{2j}$.")

    # (e) 美股共同因子
    h1 = np.array(D["h1"])
    hb = h1.mean(0)
    vm = float(np.abs(h1).max())
    a = fig.add_axes([0.045, 0.30, 0.17, 0.47])
    a.imshow(h1, aspect="auto", cmap="RdBu_r", vmin=-vm, vmax=vm, interpolation="nearest")
    tick = [r["ticker"] for r in us]
    show = ["TSM", "CHT", "NVDA", "SMH", "XLF"]
    a.set_yticks([tick.index(t) for t in show], show, fontsize=9.5)
    a.set_xticks([])
    a.tick_params(length=0)
    for s in a.spines.values():
        s.set_visible(False)
    a.set_ylabel("$h_{1i}$ of the 30 US stocks", fontsize=10.5, color=MUTED)
    head(a, "(e) US common factor", "$\\bar h_1$ = mean of the 30 rows")
    a2 = fig.add_axes([0.045, 0.215, 0.17, 0.045])
    a2.imshow(hb[None, :], aspect="auto", cmap="RdBu_r", vmin=-vm, vmax=vm, interpolation="nearest")
    a2.set_yticks([0], ["$\\bar h_1$"], fontsize=12); a2.set_xticks([]); a2.tick_params(length=0)
    for s in a2.spines.values():
        s.set_visible(False)
    a2.set_xlabel("32 dimensions", fontsize=10, color=MUTED)
    cos = [r["cos_hbar"] for r in us]
    us_d = md(D["us_date"])
    note = (f"the US side moved as one on {us_d}." if min(cos) >= 0.95 else
            f"US stocks did not move alike on {us_d}:\n③ carries what $\\bar h_1$ misses.")
    fig.text(0.045, 0.035, f"|$\\bar h_1$| = {D['hbar_norm']:.2f}, |$h_{{1i}}$| ≈ {np.mean([r['h1_norm'] for r in us]):.2f}\n"
                           f"cos($h_{{1i}}$, $\\bar h_1$) from {min(cos):.2f} to {max(cos):.2f}:\n" + note,
             fontsize=10, color=INK, va="bottom", linespacing=1.4)
    farrow(fig, (0.222, 0.53), (0.252, 0.53))

    # (f) 三條路徑頭尾相接
    ax = fig.add_axes([0.262, 0.075, 0.50, 0.70])
    gap = 3.0
    for k, c in enumerate(P["focus"]):
        r = tw[c]
        y0 = -k * gap
        p = r["par"]
        pts = [(0.0, 0.0)]
        for key in ("t1", "t2", "t3"):
            par, orth = p[key]
            pts.append((pts[-1][0] + par, pts[-1][1] + orth))
        ax.plot([-0.2, 10.3], [y0, y0], color=FAINT, lw=0.9, zorder=0)
        for i, (key, col) in enumerate((("t1", C1), ("t2", C2), ("t3", C3))):
            if r[f"{key}_norm"] > 1e-6:
                arrow(ax, (pts[i][0], y0 + pts[i][1]), (pts[i + 1][0], y0 + pts[i + 1][1]), col)
        hx, hy = pts[-1]
        ax.scatter([hx], [y0 + hy], s=40, color=INK, zorder=4)
        L = P["p2_lab"][c]
        for i, (key, col, sym) in enumerate((("t1", C1, "①"), ("t2", C2, "②"), ("t3", C3, "③"))):
            if key not in L:
                continue
            (sx, sy), (ex, ey) = pts[i], pts[i + 1]
            s = f"{sym} {r[f'{key}_norm']:.2f}"
            where = L[key]
            kw = dict(color=col, fontsize=10.5, fontweight="bold")
            if where == "above":
                ax.text((sx + ex) / 2, y0 + (sy + ey) / 2 + 0.2, s, ha="center", va="bottom", **kw)
            elif where == "right":
                ax.text(ex + 0.15, y0 + (sy + ey) / 2, s, ha="left", va="center", **kw)
            elif where == "tipright":
                ax.text(ex + 0.2, y0 + ey, s, ha="left", va="center", **kw)
            elif where == "left":
                ax.text(ex - 0.15, y0 + (sy + ey) / 2, s, ha="right", va="center", **kw)
            elif where == "below" and key == "t1":
                ax.text((sx + ex) / 2 + 0.3, y0 + (sy + ey) / 2 - 0.2, s, ha="left", va="top", **kw)
            elif where == "below":
                ax.text(ex, y0 + ey - 0.18, s, ha="center", va="top", **kw)
            elif where == "start":
                ax.text(sx + 0.2, y0 + sy, s + "  (γ < 0: points back)", ha="left", va="center", **kw)
        hs = f"|$\\hat h_{{1}}$| = {r['hhat_norm']:.2f}"
        w = L["hh"]
        if w == "above":
            ax.text(hx, y0 + hy + 0.22, hs, fontsize=12, fontweight="bold", color=INK, ha="center", va="bottom")
        elif w == "right":
            ax.text(hx + 0.3, y0 + hy, hs, fontsize=12, fontweight="bold", color=INK, ha="left", va="center")
        else:
            ax.text(hx - 0.25, y0 + hy + 0.08, hs, fontsize=12, fontweight="bold", color=INK, ha="right",
                    va="bottom")
        adr = f"ADR {r['adr']},  α = {r['alpha']:.2f}" if r["adr"] else "no ADR partner"
        ax.text(-5.2, y0 + 0.5, f"{c} {EN_NAME[c]}", fontsize=12.5, fontweight="bold", color=TW, va="bottom")
        ax.text(-5.2, y0 + 0.38, f"{adr}\nγ = {r['gamma']:+.2f}", fontsize=10, color=INK, va="top",
                linespacing=1.4)
        bt = ", ".join(f"{q['us']} {q['b']:+.2f}" for q in r["B_top"][:3])
        ax.text(10.3, y0 - 0.32, f"largest $B_{{ij}}$: {bt}", fontsize=9.5, color=C3, ha="right", va="top")
    ax.set_xlim(-5.3, 10.9); ax.set_ylim(-3 * gap - 1.05, P["p2_ytop"])
    ax.set_aspect("equal"); ax.set_anchor("N")
    ax.spines[["left"]].set_visible(False); ax.set_yticks([])
    ax.spines["bottom"].set_bounds(0, 10)
    ax.set_xticks(range(0, 11, 2))
    ax.tick_params(labelsize=9.5)
    ax.set_xlabel("→ along $\\bar h_1$ (the common US direction);   ↑ perpendicular to it", fontsize=10.5,
                  color=MUTED, x=0.66)
    head(ax, "(f) Three paths into each TW stock, added tip to tail",
         "$\\hat h_{1j} = \\alpha_j\\, h_{1,p(j)} + \\gamma_j\\, \\bar h_1 + \\sum_i B_{ij}\\,(h_{1i} - \\bar h_1)$"
         "        ① ADR identity    ② common-factor exposure    ③ residual coupling")

    # (g) 閘門融合
    g = fig.add_axes([0.815, 0.30, 0.165, 0.47])
    rows_all = D["tw"]
    pair = [r for r in rows_all if r["adr"]]
    unp = [r for r in rows_all if not r["adr"]]
    g.axhline(D["gate_mean_all"], color=FAINT, lw=1, zorder=0)
    g.scatter([r["hhat_norm"] for r in unp], [r["gate_mean"] for r in unp], s=26, color=TW_L,
              edgecolor=TW, lw=0.6, label=f"no ADR ({len(unp)})", zorder=2)
    g.scatter([r["hhat_norm"] for r in pair], [r["gate_mean"] for r in pair], s=40, marker="s", color=US,
              lw=0, label=f"ADR pair ({len(pair)})", zorder=2)
    for c, (tx, ty, ha) in P["gate_lab"].items():
        r = tw[c]
        g.annotate(f"{c}  {r['gate_mean']:.2f}", (r["hhat_norm"], r["gate_mean"]), (tx, ty), fontsize=9.5,
                   ha=ha, va="center", color=INK, fontweight="bold",
                   arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkA=2, shrinkB=3))
    g.set_ylim(0, 1); g.set_xlim(0, 10)
    g.set_xlabel("|$\\hat h_{1j}$|  (from (f))", fontsize=10.5, color=MUTED)
    g.set_ylabel("gate $g_j$ (mean of 32 dims)", fontsize=10.5, color=MUTED)
    g.tick_params(labelsize=9.5)
    g.legend(loc="lower right", fontsize=9.5, frameon=False, handletextpad=0.2)
    head(g, "(g) Gated fusion", "$h_{f,j} = g_j \\odot \\hat h_{1j} + (1 - g_j) \\odot h_{2j}$")
    lo = min(r["gate_mean"] for r in rows_all); hi = max(r["gate_mean"] for r in rows_all)
    fig.text(0.815, 0.035, f"The gate's mean is near 0.5 for\nevery stock ({lo:.2f}–{hi:.2f}). How much\n"
                           "US information a stock gets is\nset by |$\\hat h_{1j}$|; the gate mixes\n"
                           "per dimension.  → Phase 3",
             fontsize=10, color=INK, va="bottom", linespacing=1.4)
    save(fig, f"phase2_{tag}", out)


# ═════════════════════════════════════════════════════════════════ Phase 3
def _box(fig, x, y, w, h, text, fc="#ffffff", ec=INK, fs=11, bold=False, dash=False):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.008",
                                  transform=fig.transFigure, fc=fc, ec=ec, lw=1.4,
                                  ls=(0, (4, 3)) if dash else "-"))
    fig.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
             fontweight="bold" if bold else "normal", linespacing=1.3)


def phase3(D, out: Path, tag: str) -> None:
    tw = D["tw"]
    by = {r["code"]: r for r in tw}
    d = md(D["date"])
    lim = [r for r in tw if r["limit_up"]]
    if lim:   # 有收漲停並列的日子：標漲停
        marked = {r["code"] for r in lim}
        mk_name, mk_desc = "limit-up", f"filled = closed limit-up on {d}, open = did not"
    else:     # 一般日子：標當天實際報酬前 10 名
        marked = {r["code"] for r in tw if r["true_rank"] <= 10}
        mk_name, mk_desc = "actual top 10", f"filled = actual top 10 on {d}, open = the rest"
    fig = plt.figure(figsize=(16, 8.6))
    title(fig, "Phase 3 — Cross-sectional return prediction",
          f"Same day ({D['date']}). One predicted return per TW stock; the 50 stocks are ranked by it "
          f"and compared with the {d} close.")

    # (h) 預測頭、(i) 訓練目標
    x0, w = 0.03, 0.15
    fig.text(x0, 0.83, "(h) Prediction head", fontsize=13.5, fontweight="bold", color=INK)
    fig.text(x0, 0.80, "same weights for all 50 stocks", fontsize=10.5, color=MUTED)
    _box(fig, x0, 0.69, w, 0.075, "$h_{f,j}$   (32)", fc="#eef3f9", ec="#5b7fa6", fs=12)
    _box(fig, x0, 0.565, w, 0.075, "Linear + ReLU   (64)", fs=11.5)
    _box(fig, x0, 0.44, w, 0.075, "Linear   (1)", fs=11.5)
    _box(fig, x0, 0.315, w, 0.075, "$\\hat y_j$", fc=TW_L, ec=TW, fs=14, bold=True)
    for ya, yb in ((0.69, 0.64), (0.565, 0.515), (0.44, 0.39)):
        farrow(fig, (x0 + w / 2, ya), (x0 + w / 2, yb + 0.002))
    _box(fig, x0, 0.04, w, 0.21,
         "(i) Training only\n(not part of this forward pass)\n\nMSE + RankNet pairwise\n+ 0.1 × variance term\n"
         "AdamW, early stop on\nvalidation IC", fc="#f7f8fa", ec=ARROW, fs=9.8, dash=True)
    farrow(fig, (x0 + w + 0.005, 0.35), (0.225, 0.35))

    # ŷ 與實際報酬
    ax = fig.add_axes([0.275, 0.12, 0.335, 0.64])
    if lim:
        ylo = min(r["y"] for r in lim); yhi = max(r["y"] for r in lim)
        ax.axhspan(ylo - 0.0012, yhi + 0.0012, color="#fde7d6", zorder=0, lw=0)
        ax.text(P["p3_xlim"][1] - 0.007, ylo - 0.0025, f"{len(lim)} stocks closed limit-up (+9.6% to +10%): a tie",
                ha="right", va="top", fontsize=10, color=TW, fontweight="bold")
    else:
        ax.axhline(0, color=FAINT, lw=0.9, zorder=0)
    ax.axvline(0, color=FAINT, lw=0.9, zorder=0)
    on = [r for r in tw if r["code"] in marked]
    off = [r for r in tw if r["code"] not in marked]
    ax.scatter([r["yhat"] for r in on], [r["y"] for r in on], s=30, color=TW, alpha=0.85, lw=0, zorder=2)
    ax.scatter([r["yhat"] for r in off], [r["y"] for r in off], s=30, color="#ffffff", edgecolor=TW,
               lw=1.1, zorder=2)
    for c, (tx, ty, ha) in P["p3_lab"].items():
        r = by[c]
        ax.annotate(f"{c} {EN_NAME[c]}\nŷ rank {r['pred_rank']}", (r["yhat"], r["y"]), (tx, ty), fontsize=9.5,
                    ha=ha, va="center", color=INK, fontweight="bold", linespacing=1.25,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkA=1, shrinkB=3), zorder=5)
    ax.set_xlabel("ŷ, predicted log return (scale not calibrated)", fontsize=10.5, color=MUTED)
    ax.set_ylabel(f"actual log return on {d}", fontsize=10.5, color=MUTED)
    ax.set_xlim(*P["p3_xlim"]); ax.set_ylim(*P["p3_ylim"])
    ax.tick_params(labelsize=9.5)
    sx, sy = P["p3_score"]
    ax.text(sx, sy, f"IC = {D['ic']:.3f}     RankIC = {D['rank_ic']:.3f}", transform=ax.transAxes,
            fontsize=12.5, color=INK, fontweight="bold", va="bottom")
    ax.text(sx, sy - 0.06, "correlation across the 50 stocks, this day", transform=ax.transAxes,
            fontsize=10, color=MUTED, va="bottom")
    head(ax, "Predicted vs. actual", mk_desc)

    # 依 ŷ 排序
    X = 0.665
    fig.text(X, 0.83, "Ranking by ŷ", fontsize=13.5, fontweight="bold", color=INK)
    fig.text(X, 0.80, f"one cell per stock, ordered by ŷ; filled = {mk_name}", fontsize=10.5, color=MUTED)
    rk = fig.add_axes([X, 0.69, 0.31, 0.075])
    order = sorted(tw, key=lambda r: r["pred_rank"])
    for k, r in enumerate(order):
        rk.add_patch(plt.Rectangle((k, 0), 0.86, 1, fc=TW if r["code"] in marked else "#ffffff", ec=TW, lw=0.8))
    rk.set_xlim(-0.2, 50); rk.set_ylim(0, 1.0)
    rk.set_yticks([]); rk.spines[["left", "bottom"]].set_visible(False)
    rk.set_xticks([0.43, 9.43, 19.43, 29.43, 39.43, 49.43], ["1", "10", "20", "30", "40", "50"], fontsize=9.5)
    rk.tick_params(length=0)

    def hits(a, b):
        return sum(r["code"] in marked for r in order[a:b])
    n = len(order)
    extra = ""
    if not lim:
        top10 = np.mean([r["y"] for r in order[:10]]); bot10 = np.mean([r["y"] for r in order[-10:]])
        extra = f"\nmean y of the top 10 by ŷ {top10:+.4f},  bottom 10 {bot10:+.4f}"
    fig.text(X, 0.635, f"{mk_name} among the top 5: {hits(0, 5)}/5,  top 10: {hits(0, 10)}/10\n"
                       f"among the bottom 5: {hits(n - 5, n)}/5,  bottom 10: {hits(n - 10, n)}/10   "
                       f"(all 50: {len(marked)}/50)" + extra, fontsize=10.5, color=INK, va="top", linespacing=1.45)

    cols = [(X, "left", "rank"), (X + 0.03, "left", "stock"), (X + 0.192, "right", "ŷ"),
            (X + 0.25, "right", f"y ({d})"), (X + 0.259, "left", "")]
    ty = 0.505 if lim else 0.475
    for x, ha, s in cols:
        fig.text(x, ty, s, ha=ha, fontsize=10.5, color=MUTED, fontweight="bold")
    fig.add_artist(plt.Line2D([X, X + 0.31], [ty - 0.008, ty - 0.008], transform=fig.transFigure,
                              color=FAINT, lw=1))
    low = min(tw, key=lambda r: r["y"])
    show = [r["code"] for r in order[:5]] + P["p3_extra"]
    for i, c in enumerate(show):
        r = by[c]
        yy = ty - 0.038 * (i + 1)
        if i == 5:
            fig.text(X + 0.005, yy + 0.016, "⋮", fontsize=10, color=MUTED)
        yy -= 0.012 if i >= 5 else 0
        miss = bool(lim) and c == low["code"]
        if lim:
            tg = "limit-up" if r["limit_up"] else ("lowest" if miss else "")
        else:
            tg = f"actual {r['true_rank']}"
        col = TW if miss else INK
        vals = (str(r["pred_rank"]), f"{c} {SHORT.get(c, EN_NAME[c])}", f"{r['yhat']:+.3f}", f"{r['y']:+.3f}", tg)
        for (x, ha, _), s in zip(cols, vals):
            fig.text(x, yy, s, ha=ha, fontsize=10.5, color=col, fontweight="bold" if miss else "normal")
    fig.text(X, 0.135, P["miss"], fontsize=10.5, color=INK, va="bottom", linespacing=1.4)
    tie = "\nWithin the limit-up tie the order of y is only tick rounding." if lim else ""
    fig.text(X, 0.02, f"ŷ is not calibrated in level or scale (mean ŷ {D['mean_yhat']:+.3f} vs. mean y "
                      f"{D['mean_y']:+.3f};\nsd ratio {D['sd_ratio']:.1f}). IC and RankIC are cross-sectional, "
                      "so neither enters." + tie,
             fontsize=9.5, color=MUTED, va="bottom", linespacing=1.4)
    save(fig, f"phase3_{tag}", out)


def main() -> None:
    global FMT, P
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2025-09-16", choices=sorted(PRESETS))
    ap.add_argument("--fmt", choices=["svg", "png"], default="svg", help="png 給簡報用")
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures" / "method_example"))
    a = ap.parse_args()
    FMT = a.fmt
    P = PRESETS[a.date]
    tag = a.date.replace("-", "")
    D = json.loads((ROOT / "docs" / "figures" / "data" / f"method_example_{tag}.json").read_text())
    assert D["date"] == a.date
    D["us_date"] = last_before(ROOT / "data" / "raw" / "adr" / "SPY.csv", a.date)   # 台股開盤前最後一場美股
    D["tw_prev"] = last_before(ROOT / "data" / "raw" / "tw" / "2330.csv", a.date)   # 前一個台股交易日
    out = Path(a.out)
    phase1(D, out, tag)
    phase2(D, out, tag)
    phase3(D, out, tag)


if __name__ == "__main__":
    main()
