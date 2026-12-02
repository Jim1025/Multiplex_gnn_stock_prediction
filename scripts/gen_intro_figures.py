"""
gen_intro_figures.py — 緒論章節的圖（proposal_1209 Background 頁）

session_timeline：美股／台股開收盤的直式時間軸，由上往下為時間先後。
  仿 [24]（Liu et al., 2026）Figure 7 的畫法：一條向下的軸，各市場的事件標在自己那一側
  （美股在右、台股在左，黑字、用該市場的當地時間）；美股事件在左側用灰字標出台北時鐘，
  右半邊只留黑字（不標台股事件當下的美股時鐘）。
  軸上依各市場顏色加粗交易時段；最右側的括號標出「美股收盤 → 台股開盤」。

  時間依美股標準時間（冬令，台北 = ET + 13 h）：美股 9:30–16:00 ET = 台北 22:30–05:00；
  台股 9:00–13:30。夏令時美股早一小時（台北 21:30–04:00），兩個市場一樣不重疊，
  美股收盤到台股開盤從 4 小時變 5 小時。

用法：
    .venv/bin/python scripts/gen_intro_figures.py [--fmt svg|png] [--out DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# 文字轉成路徑：這台機器與 PowerPoint 都沒有 DejaVu Sans，用 "none" 會換字型、版面跑掉
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.fonttype": "path"})

ROOT = Path(__file__).resolve().parents[1]

INK, OTHER = "#1f2933", "#8a94a0"      # 事件用黑字；對側另一個市場的時鐘用灰字（同 [24]）
# 美股綠比 method_example 的 #2f7d4f 深一階：原色和台股橘在紅色盲模擬下 ΔE 只有 5.1，
# 改成 #1f5f38 後為 9.6（OKLab×100，Machado 2009），台股橘不變
US, TW = "#1f5f38", "#c2601f"
FMT = "svg"

# y = 台北時間，以「第 t 天 00:00」起算的小時數（冬令）；由上往下遞增
# (y, 市場, 本地標籤, 對側灰字)
EVENTS = [
    (-1.5, "US", "US day $t-1$ 9:30 am (open)",   "TW day $t-1$ 10:30 pm"),
    (5.0,  "US", "US day $t-1$ 4:00 pm (close)",  "TW day $t$ 5:00 am"),
    (9.0,  "TW", "TW day $t$ 9:00 am (open)",     "US day $t-1$ 8:00 pm"),
    (13.5, "TW", "TW day $t$ 1:30 pm (close)",    "US day $t$ 12:30 am"),
    (22.5, "US", "US day $t$ 9:30 am (open)",     "TW day $t$ 10:30 pm"),
    (29.0, "US", "US day $t$ 4:00 pm (close)",    "TW day $t+1$ 5:00 am"),
    (33.0, "TW", "TW day $t+1$ 9:00 am (open)",   "US day $t$ 8:00 pm"),
    (37.5, "TW", "TW day $t+1$ 1:30 pm (close)",  "US day $t+1$ 12:30 am"),
]
SESSIONS = [(-1.5, 5.0, "US"), (9.0, 13.5, "TW"), (22.5, 29.0, "US"), (33.0, 37.5, "TW")]
BAR_W = 0.36   # 交易時段長條的寬度（x 資料單位）


def _session(ax, y0, y1, mkt, x=0.0):
    """交易時段長條。仿整體比較圖（eval_plan_overall）的第一折／第二折：美股實心、
    台股白底加同色斜線 "///"，黑白印刷也分得出來（不靠顏色辨識）。"""
    if mkt == "US":
        kw = dict(fc=US, ec=US, lw=1.2)
    else:
        kw = dict(fc="white", ec=TW, hatch="///", lw=1.5)
    ax.add_patch(Rectangle((x - BAR_W / 2, y0), BAR_W, y1 - y0, zorder=3, **kw))


def session_timeline(out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.4, 6.6))
    ax.set_xlim(-6.6, 8.6)
    ax.set_ylim(41.5, -6.2)                     # 反轉：時間由上往下
    ax.axis("off")

    # 軸與向下箭頭
    ax.annotate("", xy=(0, 41.0), xytext=(0, -3.5),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.0, mutation_scale=18))
    # 交易時段：美股實心、台股斜線（白底蓋住軸線），黑白印刷靠填法區分
    for y0, y1, mkt in SESSIONS:
        _session(ax, y0, y1, mkt)

    for y, mkt, label, other in EVENTS:
        ax.plot([-0.32, 0.32], [y, y], color=INK, lw=2.0, zorder=4)
        main_x, other_x = (0.5, -0.5) if mkt == "US" else (-0.5, 0.5)
        main_ha, other_ha = ("left", "right") if mkt == "US" else ("right", "left")
        ax.text(main_x, y, label, ha=main_ha, va="center", color=INK, fontsize=12)
        if mkt == "US":                         # 右半邊只留黑字：台股事件不標美股時鐘
            ax.text(other_x, y, other, ha=other_ha, va="center", color=OTHER, fontsize=11)

    # 欄名：左台股、右美股
    ax.text(-0.62, -4.2, "Taiwan (TWSE)", ha="right", va="bottom", color=INK, fontsize=13, fontweight="bold")
    ax.text(0.62, -4.2, "US (NYSE / Nasdaq)", ha="left", va="bottom", color=INK, fontsize=13, fontweight="bold")

    # 欄名旁的圖例：和軸上的交易時段同樣畫法（文字用墨色）
    for x, mkt in ((-0.24, "TW"), (0.24, "US")):
        _session(ax, -5.4, -4.2, mkt, x=x)

    # 美股 day t 收盤 → 台股 day t+1 開盤：最右側的括號
    xb = 5.9
    ax.plot([xb - 0.25, xb, xb, xb - 0.25], [29.0, 29.0, 33.0, 33.0], color=INK, lw=1.4)
    ax.text(xb + 0.15, 31.0, "overnight\nlead\n4–5 h", ha="left", va="center", color=INK,
            fontsize=12, fontweight="bold", linespacing=1.15)
    # 台股收盤到美股開盤之間：兩個交易時段不重疊
    ax.text(0.5, 18.0, "no overlap", ha="left", va="center", color=INK, fontsize=12, style="italic")

    fig.text(0.01, 0.01,
             "Clocks in winter time (Taipei = ET + 13 h). In US summer time the US session is 1 h earlier\n"
             "and the gap to the Taiwan open is 5 h; the sessions never overlap.",
             fontsize=9, color=OTHER, va="bottom", linespacing=1.2)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.08)

    out.mkdir(parents=True, exist_ok=True)
    p = (out / "session_timeline").with_suffix("." + FMT)
    fig.savefig(p, dpi=220 if FMT == "png" else None, facecolor="white")
    plt.close(fig)
    return p


def main() -> None:
    global FMT
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", choices=["svg", "png"], default="svg", help="png 給簡報用")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "figures" / "intro")
    args = ap.parse_args()
    FMT = args.fmt
    print(session_timeline(args.out))


if __name__ == "__main__":
    main()
