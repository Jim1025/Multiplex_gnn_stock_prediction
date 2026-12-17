"""背景頁 GNN layers 的示意圖：上 = GATv2（每條邊一個注意力權重 a_ij），下 = R-GCN（每種關係一個 W_r，取鄰居平均，加自身項 W_0）。
樣式與 multilayer_types 一致。

用法：python scripts/gen_gnn_layers_background.py   # 寫 docs/figures/background/gnn_layers.{svg,png}
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Ellipse, Arc

OUT = Path(__file__).resolve().parents[1] / "docs/figures/background"
plt.rcParams["svg.fonttype"] = "path"
GREEN, ORANGE, BLUE, GRAY = "#43a047", "#fb8c00", "#1e88e5", "0.35"


def node(ax, xy, label, color, size=900):
    ax.scatter(*xy, s=size, c=color, edgecolors="white", linewidths=1.5, zorder=5)
    ax.text(*xy, label, ha="center", va="center", fontsize=11, color="white", zorder=6)


def arrow(ax, a, b, lw, color=GRAY, rad=0.0, shrink=17):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=lw, color=color,
                                 shrinkA=shrink, shrinkB=shrink, connectionstyle=f"arc3,rad={rad}", zorder=3))


fig, axes = plt.subplots(2, 1, figsize=(6.4, 8.4))

# (a) GATv2：中心 i，四個鄰居，線寬 = 注意力權重
ax = axes[0]
c = np.array([0.0, 0.0])
nbr = {"j1": (-1.6, 0.9), "j2": (1.6, 0.9), "j3": (-1.6, -0.9), "j4": (1.6, -0.9)}
alpha = {"j1": 0.45, "j2": 0.30, "j3": 0.15, "j4": 0.10}
for k, p in nbr.items():
    arrow(ax, p, c, lw=1 + 10 * alpha[k])
    mid = (np.array(p) + c) / 2
    ax.text(mid[0], mid[1] + 0.22, f"$a_{{ij}}$ = {alpha[k]:.2f}", ha="center", fontsize=10, color="0.2")
    node(ax, p, k, GREEN)
node(ax, c, "i", ORANGE, 1200)
ax.text(0, -1.75, "Each neighbour gets its own learned weight $a_{ij}$ (softmax, sums to 1)",
        ha="center", fontsize=10)
ax.set_title("(a) GATv2: attention over neighbours", fontsize=12, loc="left")
ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.0, 1.6); ax.set_aspect("equal"); ax.axis("off")

# (b) R-GCN：兩種關係各自取平均再乘 W_r，自身項 W_0
ax = axes[1]
r1 = {"k1": (-1.9, 1.0), "k2": (-1.9, 0.0), "k3": (-1.9, -1.0)}
r2 = {"m1": (1.9, 0.6), "m2": (1.9, -0.6)}
ax.add_patch(Ellipse((-1.9, 0.0), 1.1, 2.9, fc=GREEN, alpha=0.15, ec=GREEN, zorder=1))
ax.add_patch(Ellipse((1.9, 0.0), 1.1, 2.1, fc=BLUE, alpha=0.15, ec=BLUE, zorder=1))
ax.text(-1.9, 1.7, "Relation r₁", ha="center", fontsize=10, color=GREEN, fontweight="bold")
ax.text(1.9, 1.3, "Relation r₂", ha="center", fontsize=10, color=BLUE, fontweight="bold")
for k, p in r1.items():
    arrow(ax, p, c, lw=2, color=GREEN)
    node(ax, p, k, GREEN)
for k, p in r2.items():
    arrow(ax, p, c, lw=2, color=BLUE)
    node(ax, p, k, BLUE)
ax.text(-1.0, 0.75, "W₁ · mean", ha="center", fontsize=10, color=GREEN)
ax.text(1.0, 0.65, "W₂ · mean", ha="center", fontsize=10, color=BLUE)
ax.add_patch(Arc((0, 0.5), 0.55, 0.55, theta1=-50, theta2=230, lw=2, color=ORANGE, zorder=4))
ax.annotate("", xy=(0.18, 0.31), xytext=(0.24, 0.40),
            arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2, mutation_scale=14), zorder=4)
ax.text(0, 0.88, "W₀ (self)", ha="center", fontsize=10, color=ORANGE)
node(ax, c, "i", ORANGE, 1200)
ax.text(0, -1.75, "Same-type neighbours share one weight; the node keeps its own term",
        ha="center", fontsize=10)
ax.set_title("(b) R-GCN: one weight per relation type", fontsize=12, loc="left")
ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.0, 1.9); ax.set_aspect("equal"); ax.axis("off")

h = [plt.Line2D([], [], color=ORANGE, marker="o", ls="", ms=10, label="Target node i"),
     plt.Line2D([], [], color=GRAY, lw=2, label="Message to i")]
fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0.03, 1, 1))
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "gnn_layers.svg")
fig.savefig(OUT / "gnn_layers.png", dpi=220)
print(OUT)
