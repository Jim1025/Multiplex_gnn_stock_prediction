"""
gen_problem_example_figure.py — 第一章 Problem 頁（p5）右側的小例子表

三檔台股的開盤跳空和美股的相關（2019-01-02 ~ 2025-12-31，全樣本描述統計）：
  共同走勢 = 30 檔美股平均報酬；「beyond」兩欄是扣掉共同走勢後的偏相關；
  其他美股連結取 29 檔中最大者（樣本內）。數字來自 data/raw 的價格，2026-12-03 計算。

用法：
    .venv/bin/python scripts/gen_problem_example_figure.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path"})
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "problem_example"
INK, MUTED, TW = "#1f2933", "#5b6672", "#c2601f"
C1, C2, C3 = "#b45309", "#2f7d4f", "#6d5bb0"   # ① common factor、② ADR identity、③ residual

cols = ["2330\nSemis", "2882\nFinancial", "1301\nPlastics"]
rows = [("Common US move", "P1", C1, ["0.62", "0.48", "0.43"]),
        ("Own ADR,\nbeyond common", "P2", C2, ["TSM 0.37", "–", "–"]),
        ("Best other US link,\nbeyond common", "P3", C3, ["SMH 0.21", "SPY 0.23", "XLB 0.19"])]

fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.set_xlim(0, 4.6); ax.set_ylim(-0.3, 4); ax.axis("off")
for k, c in enumerate(cols):
    ax.text(2.15 + k * 0.95, 3.55, c, ha="center", va="center", fontsize=11.5, color=TW, fontweight="bold")
ax.plot([0, 4.6], [3.15, 3.15], color=INK, lw=1)
for i, (lab, p, col, vals) in enumerate(rows):
    y = 2.65 - i * 0.9
    ax.text(0.0, y, lab, ha="left", va="center", fontsize=10.5, color=INK)
    ax.text(1.62, y, p, ha="center", va="center", fontsize=11, color=col, fontweight="bold")
    for k, v in enumerate(vals):
        ax.text(2.15 + k * 0.95, y, v, ha="center", va="center", fontsize=11.5, color=col if v != "–" else MUTED,
                fontweight="bold" if v != "–" else "normal")
    ax.plot([0, 4.6], [y - 0.45, y - 0.45], color="#d5dae1", lw=0.8)
ax.text(0, -0.15, "Correlation with the TW opening gap, 2019–2025.\n"
                 "Exposure to the common move ranges 9× (β 0.06 to 0.53).",
        ha="left", va="center", fontsize=9.5, color=MUTED, linespacing=1.35)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "problem_example.svg", bbox_inches="tight")
fig.savefig(OUT / "problem_example.png", dpi=220, bbox_inches="tight")
print("寫入", OUT)
