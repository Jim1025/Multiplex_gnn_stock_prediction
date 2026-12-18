"""背景頁 Factor exposure and learned links 的示意圖：
上 = 單因子模型（共同走勢 f 以不同曝險 β_j 傳到各股，再加各股自己的 ε_j），
下 = 學出來的圖結構（未知連結先全部當候選，訓練後權重 B_ij 決定哪些邊留下；i 送、j 收，與方法章的 B 同向）。
樣式與 multilayer_types、gnn_layers 一致。

用法：python scripts/gen_factor_background.py   # 寫 docs/figures/background/factor_exposure.{svg,png}
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / "docs/figures/background"
plt.rcParams["svg.fonttype"] = "path"
GREEN, ORANGE, BLUE, GRAY = "#43a047", "#fb8c00", "#1e88e5", "0.35"


def node(ax, xy, label, color, size=900, fs=11):
    ax.scatter(*xy, s=size, c=color, edgecolors="white", linewidths=1.5, zorder=5)
    ax.text(*xy, label, ha="center", va="center", fontsize=fs, color="white", zorder=6)


def arrow(ax, a, b, lw, color=GRAY, ls="-", alpha=1.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=lw, color=color,
                                 ls=ls, alpha=alpha, shrinkA=17, shrinkB=17, zorder=3))


fig, axes = plt.subplots(2, 1, figsize=(6.4, 8.4))

# (a) 單因子模型：f → r_j，線寬 = β_j；ε_j 從下方加入
ax = axes[0]
f = (-1.8, 0.0)
stocks = {"1": ((1.2, 1.1), 0.9), "2": ((1.2, 0.0), 0.5), "3": ((1.2, -1.1), 0.1)}
node(ax, f, "$f$", BLUE, 1400, 15)
ax.text(f[0], -0.55, "shared move", ha="center", fontsize=10, color=BLUE)
for k, ((x, y), b) in stocks.items():
    arrow(ax, f, (x, y), lw=1 + 8 * b, color=GRAY)
    ax.text((f[0] + x) / 2 - 0.1, (f[1] + y) / 2 + 0.18, f"$\\beta_{k}$ = {b}", ha="center", fontsize=10, color="0.2")
    node(ax, (x, y), f"$r_{k}$", ORANGE)
    ax.text(x + 0.45, y, f"+ $\\varepsilon_{k}$", ha="left", va="center", fontsize=11, color=GREEN)
ax.text(-0.3, -1.85, r"$r_j = \beta_j f + \varepsilon_j$: one shared move $f$, a different exposure $\beta_j$ per stock",
        ha="center", fontsize=10)
ax.set_title("(a) Single-factor model", fontsize=12, loc="left")
ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.1, 1.7); ax.set_aspect("equal"); ax.axis("off")

# (b) 學出來的圖結構：左 = 候選（全部虛線），右 = 學完（權重決定粗細）
ax = axes[1]
src = [(-2.2, 0.9), (-2.2, 0.0), (-2.2, -0.9)]
dst = [(-0.8, 0.9), (-0.8, 0.0), (-0.8, -0.9)]
learned = {(0, 0): 0.9, (1, 1): 0.6, (2, 0): 0.3, (0, 2): 0.05, (1, 0): 0.02, (2, 2): 0.7}
for side, dx in (("before", 0.0), ("after", 3.0)):
    for a, s in enumerate(src):
        for b, d in enumerate(dst):
            p, q = (s[0] + dx, s[1]), (d[0] + dx, d[1])
            if side == "before":
                arrow(ax, p, q, lw=1, ls="--", color="0.6")
            else:
                w = learned.get((a, b), 0.0)
                if w > 0.04:
                    arrow(ax, p, q, lw=1 + 6 * w, color=GRAY)
    for i, s in enumerate(src):
        node(ax, (s[0] + dx, s[1]), f"$i_{i+1}$", GREEN)
    for i, d in enumerate(dst):
        node(ax, (d[0] + dx, d[1]), f"$j_{i+1}$", ORANGE)
# 兩條學到的邊標上 B_ij（與式子 h_j' = Σ_i B_ij h_i 對應）
ax.text(1.5, 1.08, "$B_{11}$ = 0.9", ha="center", fontsize=9.5, color="0.2")
ax.text(1.5, -1.25, "$B_{33}$ = 0.7", ha="center", fontsize=9.5, color="0.2")
ax.annotate("", xy=(0.45, 0), xytext=(-0.45, 0),
            arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.5, mutation_scale=18))
ax.text(0.0, 0.2, "train", ha="center", fontsize=10, color=BLUE)
ax.text(-1.5, 1.5, "All candidate links", ha="center", fontsize=10)
ax.text(1.5, 1.5, "Learned weights $B_{ij}$", ha="center", fontsize=10)
ax.text(0.0, -1.75, r"$h_j^{\prime} = \sum_i B_{ij}\, h_i$: link weights $B$ are learned with the model",
        ha="center", fontsize=10)
ax.set_title("(b) Learned graph structure", fontsize=12, loc="left")
ax.set_xlim(-2.7, 2.8); ax.set_ylim(-1.9, 1.8); ax.set_aspect("equal"); ax.axis("off")

h = [plt.Line2D([], [], color=GRAY, lw=4, label="Weight (width = size)"),
     plt.Line2D([], [], color="0.6", lw=1, ls="--", label="Candidate link")]
fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0.03, 1, 1))
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "factor_exposure.svg")
fig.savefig(OUT / "factor_exposure.png", dpi=220)
print(OUT)
