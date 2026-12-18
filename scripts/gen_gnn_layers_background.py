"""背景頁 GNN 的示意圖（proposal_1223 第 8 頁）。

上 (a)：一般的訊息傳遞，一層只收直接鄰居 N(i) 與自己；k 不是 i 的鄰居，要兩層才會到。
下左 (b)：GATv2，每條邊一個學出來的注意力權重 a_ij，含自身 a_ii（softmax，總和為 1；實作 add_self_loops=True）。
下右 (c)：R-GCN，每種關係一個 W_r，取鄰居平均，另加自身項 W_0。
拼字統一用美式 neighbor（與投影片文字一致，教授 12-23 備註）。樣式與 multilayer_types 一致。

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
GREEN, ORANGE, BLUE, GRAY, LIGHT = "#43a047", "#fb8c00", "#1e88e5", "0.35", "0.75"


def node(ax, xy, label, color, size=900, text="white"):
    ax.scatter(*xy, s=size, c=color, edgecolors="white", linewidths=1.5, zorder=5)
    ax.text(*xy, label, ha="center", va="center", fontsize=11, color=text, zorder=6)


def arrow(ax, a, b, lw, color=GRAY, rad=0.0, shrink=17, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=14, lw=lw, color=color,
                                 shrinkA=shrink, shrinkB=shrink, connectionstyle=f"arc3,rad={rad}", zorder=3))


def self_loop(ax, c, color, top=0.5):
    ax.add_patch(Arc((c[0], c[1] + top), 0.55, 0.55, theta1=-50, theta2=230, lw=2, color=color, zorder=4))
    ax.annotate("", xy=(c[0] + 0.18, c[1] + top - 0.19), xytext=(c[0] + 0.24, c[1] + top - 0.10),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2, mutation_scale=14), zorder=4)


fig = plt.figure(figsize=(6.4, 7.4))
gs = fig.add_gridspec(2, 2, height_ratios=(0.8, 1), hspace=0.1, wspace=0.02)
c = np.array([0.0, 0.0])

# (a) 訊息傳遞：三步（訊息、匯總、更新）；k 只連到 j3，不是 i 的鄰居
ax = fig.add_subplot(gs[0, :])
nbr = {"j1": (-1.9, 0.95), "j2": (-1.9, -0.85), "j3": (1.6, 0.95)}
k = (3.1, 0.2)
for name, p in nbr.items():
    arrow(ax, p, c, lw=2.2)
    node(ax, p, name, GREEN)
arrow(ax, k, nbr["j3"], lw=1.4, color=LIGHT, style="-")
node(ax, k, "k", LIGHT)
ax.text(k[0], k[1] - 0.48, "not a neighbor\n(reached by a 2nd layer)", ha="center", va="top", fontsize=9, color="0.4")
self_loop(ax, c, ORANGE, top=0.42)
ax.text(0.0, 0.85, "itself", ha="center", fontsize=9.5, color=ORANGE)
node(ax, c, "i", ORANGE, 1200)
ax.text(-1.05, 0.62, r"① message $W h_j$", ha="center", fontsize=10, color="0.15", rotation=-26)
ax.text(0.0, -0.55, r"② aggregate $\sum_j c_{ij}\, W h_j$", ha="center", va="top", fontsize=10, color="0.15")
ax.text(0.0, -0.98, r"③ update $h_i \rightarrow h_i^{\prime}$", ha="center", va="top", fontsize=10, color=ORANGE)
ax.set_title("(a) Message passing: one layer, direct neighbors only", fontsize=12, loc="left")
ax.set_xlim(-2.8, 4.0); ax.set_ylim(-1.45, 1.35); ax.set_aspect("equal"); ax.axis("off")

# (b) GATv2：線寬 = 注意力權重 a_ij
ax = fig.add_subplot(gs[1, 0])
nb = {"j1": (-1.25, 1.0), "j2": (1.25, 1.0), "j3": (0.0, -1.35)}
att = {"j1": 0.45, "j2": 0.30, "j3": 0.15}    # 自身 a_ii = 0.10，合計 1
pos = {"j1": (-0.95, 0.30), "j2": (0.95, 0.30), "j3": (0.55, -0.72)}
for name, p in nb.items():
    arrow(ax, p, c, lw=1 + 10 * att[name])
    ax.text(*pos[name], f"$a_{{ij}}$={att[name]:.2f}", ha="center", fontsize=9.5, color="0.2")
    node(ax, p, name, GREEN, 700)
self_loop(ax, c, ORANGE, top=0.48)
ax.text(0, 0.92, "$a_{ii}$=0.10", ha="center", fontsize=9.5, color=ORANGE)
node(ax, c, "i", ORANGE, 950)
ax.text(0, -2.05, "learned weight $a_{ij}$ per edge\n(softmax with itself, sums to 1)", ha="center", fontsize=9.5)
ax.set_title("(b) GATv2: how much, learned", fontsize=11.5, loc="left")
ax.set_xlim(-1.9, 1.9); ax.set_ylim(-2.55, 1.6); ax.set_aspect("equal"); ax.axis("off")

# (c) R-GCN：兩種關係各自取平均再乘 W_r，自身項 W_0
ax = fig.add_subplot(gs[1, 1])
r1 = {"j1": (-1.35, 0.75), "j2": (-1.35, -0.75)}
r2 = {"j3": (1.35, 0.0)}
ax.add_patch(Ellipse((-1.35, 0.0), 0.85, 2.45, fc=GREEN, alpha=0.15, ec=GREEN, zorder=1))
ax.add_patch(Ellipse((1.35, 0.0), 0.85, 1.0, fc=BLUE, alpha=0.15, ec=BLUE, zorder=1))
ax.text(-1.35, 1.4, "type $r_1$", ha="center", fontsize=9.5, color=GREEN, fontweight="bold")
ax.text(1.35, 0.7, "type $r_2$", ha="center", fontsize=9.5, color=BLUE, fontweight="bold")
for name, p in r1.items():
    arrow(ax, p, c, lw=2, color=GREEN, shrink=15)
    node(ax, p, name, GREEN, 700)
for name, p in r2.items():
    arrow(ax, p, c, lw=2, color=BLUE, shrink=15)
    node(ax, p, name, BLUE, 700)
ax.text(-0.8, -0.02, "$W_1$·mean", ha="center", va="center", fontsize=9, color=GREEN)
ax.text(0.72, -0.42, "$W_2$", ha="center", fontsize=9.5, color=BLUE)
self_loop(ax, c, ORANGE)
ax.text(0, 0.9, "$W_0$ (self)", ha="center", fontsize=9.5, color=ORANGE)
node(ax, c, "i", ORANGE, 950)
ax.text(0, -2.05, "one weight $W_r$ per edge type\n+ own term $W_0$", ha="center", fontsize=9.5)
ax.set_title("(c) R-GCN: how much, by type", fontsize=11.5, loc="left")
ax.set_xlim(-1.9, 1.9); ax.set_ylim(-2.55, 1.6); ax.set_aspect("equal"); ax.axis("off")

h = [plt.Line2D([], [], color=ORANGE, marker="o", ls="", ms=10, label="Target node $i$"),
     plt.Line2D([], [], color=GREEN, marker="o", ls="", ms=10, label=r"Neighbor $j \in \mathcal{N}(i)$"),
     plt.Line2D([], [], color=GRAY, lw=2, label="Message to $i$")]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=10)
fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.07)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "gnn_layers.svg")
fig.savefig(OUT / "gnn_layers.png", dpi=220)
print(OUT)
