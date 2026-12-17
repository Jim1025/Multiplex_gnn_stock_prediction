"""背景頁的多層圖示意：上 = multiplex（同節點、按關係分層），下 = multi-market（每層自己的節點）。
樣式仿 networkx 多層圖：半透明平行四邊形平面、編號節點、灰色層內邊、灰色虛線跨層邊。

用法：python scripts/gen_multilayer_background.py   # 寫 docs/figures/background/multilayer_types.{svg,png}
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

OUT = Path(__file__).resolve().parents[1] / "docs/figures/background"
SKEW, SQUASH = 0.45, 0.42  # 平面傾斜與壓扁

def proj(x, y, z):
    return x + SKEW * y, SQUASH * y + z

def plane(ax, z, face, edge):
    pts = [proj(*p, z) for p in [(-0.1, -0.1), (1.1, -0.1), (1.1, 1.1), (-0.1, 1.1)]]
    ax.add_patch(Polygon(pts, closed=True, fc=face, ec=edge, alpha=0.35, lw=1, zorder=1))

def nodes(ax, pos, z, color, labels):
    for k, (x, y) in pos.items():
        px, py = proj(x, y, z)
        ax.scatter(px, py, s=260, c=color, edgecolors="white", linewidths=1, zorder=5)
        ax.text(px, py, labels[k], ha="center", va="center", fontsize=7, color="white", zorder=6)

def edges(ax, pos_a, za, pos_b, zb, pairs, **kw):
    for a, b in pairs:
        (x1, y1), (x2, y2) = proj(*pos_a[a], za), proj(*pos_b[b], zb)
        ax.plot([x1, x2], [y1, y2], zorder=kw.pop("zorder", 3) if False else 3, **kw)

rng = np.random.default_rng(3)

def panel(ax, layers, inter, title):
    for L in layers:
        plane(ax, L["z"], L["face"], L["edge"])
    for a, b, pairs in inter:
        edges(ax, a["pos"], a["z"], b["pos"], b["z"], pairs, color="0.45", ls="--", lw=0.9)
    for L in layers:
        edges(ax, L["pos"], L["z"], L["pos"], L["z"], L["intra"], color="0.35", lw=1.0)
        nodes(ax, L["pos"], L["z"], L["node"], L["labels"])
        lx, ly = proj(-0.15, 0.5, L["z"])
        ax.text(lx - 0.05, ly, L["name"], ha="right", va="center", fontsize=10, color=L["edge"], fontweight="bold")
    ax.set_title(title, fontsize=12, loc="left")
    ax.set_aspect("equal"); ax.axis("off")

def rand_pos(n):
    return {i: tuple(rng.uniform(0.05, 0.95, 2)) for i in range(n)}

def rand_edges(n, m):
    s = set()
    while len(s) < m:
        a, b = sorted(rng.choice(n, 2, replace=False)); s.add((int(a), int(b)))
    return sorted(s)

fig, axes = plt.subplots(2, 1, figsize=(6.4, 8.4))

# (a) Multiplex：同一組 8 個節點，兩種關係
base = {0:(0.10,0.20),1:(0.85,0.75),2:(0.30,0.55),3:(0.45,0.10),4:(0.70,0.25),5:(0.55,0.60),6:(0.20,0.88),7:(0.90,0.20)}
lab = {i: str(i) for i in range(8)}
ra = dict(z=1.0, pos=base, intra=[(0,2),(2,6),(2,5),(5,1),(3,4),(4,7),(0,3)], labels=lab, name="Relation A",
          face="#a5d6a7", edge="#2e7d32", node="#43a047")
rb = dict(z=0.0, pos=base, intra=[(0,3),(3,5),(5,6),(1,7),(4,5),(2,6),(4,1)], labels=lab, name="Relation B",
          face="#ffcc80", edge="#e65100", node="#fb8c00")
panel(axes[0], [ra, rb], [(ra, rb, [(i, i) for i in range(8)])],
      "(a) Multiplex graph: same nodes, one layer per relation")

# (b) Multi-market：每層自己的節點，只有少數跨層邊
us = dict(z=1.0, pos={0:(0.15,0.30),1:(0.40,0.75),2:(0.55,0.25),3:(0.80,0.60),4:(0.25,0.90),5:(0.90,0.15),6:(0.65,0.95)}, labels={i: f"U{i+1}" for i in range(7)}, name="Market 1",
          face="#a5d6a7", edge="#2e7d32", node="#43a047")
us["intra"] = [(0,1),(1,4),(1,3),(2,3),(2,5),(3,6),(0,2)]
tw = dict(z=0.0, pos={0:(0.10,0.15),1:(0.30,0.50),2:(0.50,0.15),3:(0.70,0.45),4:(0.90,0.80),5:(0.15,0.85),6:(0.55,0.80),7:(0.88,0.20),8:(0.35,0.95)}, labels={i: f"T{i+1}" for i in range(9)}, name="Market 2",
          face="#ffcc80", edge="#e65100", node="#fb8c00")
tw["intra"] = [(0,1),(1,2),(2,3),(3,4),(1,5),(5,8),(6,8),(3,7),(1,6)]
panel(axes[1], [us, tw], [(us, tw, [(0, 1), (3, 6), (5, 7)])],
      "(b) Different nodes per layer (e.g., two markets)")

h = [plt.Line2D([], [], color="0.35", lw=1, label="Intra-layer edge"),
     plt.Line2D([], [], color="0.45", ls="--", lw=0.9, label="Inter-layer edge")]
fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0.03, 1, 1))
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["svg.fonttype"] = "path"
fig.savefig(OUT / "multilayer_types.svg")
fig.savefig(OUT / "multilayer_types.png", dpi=220)
print(OUT)
