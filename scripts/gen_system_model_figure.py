"""第三章 System model 圖：雙層圖，符號直接標在圖上。
美股層（相關邊 A₁(t)）、台股層三群（同群邊 𝒩_s(j)），跨層三條路徑：
ADR 恆等（α_j，虛線）、市場因子 h̄₁（γ_j，細線）、殘差耦合（B_ij，點線）；左側時間軸 US day t−1 → TW day t。
台股三群與第一章 Problem 頁的例子同檔（2330、2882、1301）。

用法：python scripts/gen_system_model_figure.py   # 寫 docs/figures/system_model/system_model.{svg,png}
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / "docs/figures/system_model"
plt.rcParams["svg.fonttype"] = "path"
GREEN, ORANGE, BLUE, PURPLE, GRAY = "#43a047", "#fb8c00", "#1e88e5", "#8e24aa", "0.35"
SKEW, SQUASH = 0.45, 0.42
Z_US, Z_TW, Z_F = 2.0, 0.0, 1.0


def proj(x, y, z):
    return x + SKEW * y, SQUASH * y + z


def plane(ax, z, face, edge, name):
    pts = [proj(*p, z) for p in [(-0.1, -0.1), (2.1, -0.1), (2.1, 1.1), (-0.1, 1.1)]]
    ax.add_patch(Polygon(pts, closed=True, fc=face, ec=edge, alpha=0.3, lw=1, zorder=1))
    x, y = proj(2.12, 1.0, z)
    ax.text(x + 0.05, y, name, ha="left", va="center", fontsize=11, color=edge, fontweight="bold")


def node(ax, p, label, color, size=620, fs=7.5):
    ax.scatter(*p, s=size, c=color, edgecolors="white", linewidths=1.2, zorder=6)
    ax.text(*p, label, ha="center", va="center", fontsize=fs, color="white", zorder=7, fontweight="bold")


def line(ax, a, b, **kw):
    ax.plot([a[0], b[0]], [a[1], b[1]], **kw)


def tag(ax, p, s, color, dx=0.0, dy=0.0, fs=10):
    ax.text(p[0] + dx, p[1] + dy, s, color=color, fontsize=fs, ha="center", va="center", zorder=8,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))


fig, ax = plt.subplots(figsize=(8.4, 6.6))

# 美股層
us_xy = {"TSM": (0.35, 0.30), "UMC": (0.85, 0.15), "ASML": (0.30, 0.85),
         "SMH": (1.15, 0.65), "SPY": (1.75, 0.35)}
US = {k: proj(*v, Z_US) for k, v in us_xy.items()}
plane(ax, Z_US, "#a5d6a7", "#2e7d32", "L1: US")
for a, b in [("TSM", "UMC"), ("TSM", "ASML"), ("TSM", "SMH"), ("UMC", "SMH"), ("ASML", "SMH"), ("SMH", "SPY")]:
    line(ax, US[a], US[b], color=GRAY, lw=1.1, zorder=3)
tag(ax, ((US["SMH"][0] + US["SPY"][0]) / 2, (US["SMH"][1] + US["SPY"][1]) / 2), r"$A_1(t)$", "#2e7d32", dy=0.12)

# 台股層：三群
tw_xy = {"2330": (0.30, 0.35), "2303": (0.75, 0.15), "3711": (0.55, 0.75),
         "2882": (1.30, 0.30), "2891": (1.45, 0.80), "1301": (1.95, 0.45)}
TW = {k: proj(*v, Z_TW) for k, v in tw_xy.items()}
plane(ax, Z_TW, "#ffcc80", "#e65100", "L2: TW")
for a, b in [("2330", "2303"), ("2330", "3711"), ("2303", "3711"), ("2882", "2891")]:
    line(ax, TW[a], TW[b], color=GRAY, lw=1.1, zorder=3)
for lab, (x, y) in {"Semiconductors": (0.5, -0.02), "Financials": (1.35, -0.02), "Plastics": (1.95, 0.12)}.items():
    p = proj(x, y, Z_TW)
    ax.text(p[0], p[1] - 0.02, lab, fontsize=8, color="0.25", ha="center", va="top", style="italic")
tag(ax, ((TW["2330"][0] + TW["3711"][0]) / 2, (TW["2330"][1] + TW["3711"][1]) / 2), r"$\mathcal{N}_s(j)$", "#e65100", dx=-0.45, dy=0.05)

# 市場因子節點
F = (proj(1.05, 0.5, Z_F)[0] + 0.55, Z_F + 0.3)
for k in US:  # 平均：美股各點 → h̄₁（淡線）
    line(ax, US[k], F, color=BLUE, lw=0.5, alpha=0.35, zorder=2)
for k in TW:
    line(ax, F, TW[k], color=BLUE, lw=0.9, zorder=2)
tag(ax, ((F[0] + TW["2891"][0]) / 2, (F[1] + TW["2891"][1]) / 2), r"$\gamma_j$", BLUE, dx=0.1)

# ADR 恆等：虛線，α_j
for u, t in [("TSM", "2330"), ("UMC", "2303")]:
    line(ax, US[u], TW[t], color=GREEN, lw=1.8, ls=(0, (5, 3)), zorder=4)
tag(ax, ((US["TSM"][0] + TW["2330"][0]) / 2, (US["TSM"][1] + TW["2330"][1]) / 2), r"$\alpha_j$", GREEN, dx=-0.15)

# 殘差耦合：點線，B_ij
for u, t in [("SMH", "2330"), ("SPY", "2882")]:
    line(ax, US[u], TW[t], color=PURPLE, lw=1.8, ls=(0, (1, 2)), zorder=4)
m = (0.35 * US["SMH"][0] + 0.65 * TW["2330"][0], 0.35 * US["SMH"][1] + 0.65 * TW["2330"][1])
tag(ax, m, r"$B_{ij}$", PURPLE, dx=0.16)

for k, p in US.items():
    node(ax, p, k, GREEN)
for k, p in TW.items():
    node(ax, p, k, ORANGE)
node(ax, F, r"$\bar{h}_1$", BLUE, size=1000, fs=12)
ax.text(F[0] + 0.22, F[1], "= mean of US states", fontsize=8.5, color=BLUE, va="center")

# 時間軸
tx = -0.55
ax.add_patch(FancyArrowPatch((tx, Z_US + 0.2), (tx, Z_TW + 0.2), arrowstyle="-|>", mutation_scale=16,
                             lw=2, color="0.3"))
ax.text(tx - 0.08, Z_US + 0.2, "US day t−1", ha="right", va="center", fontsize=10)
ax.text(tx - 0.08, Z_TW + 0.2, "TW day t", ha="right", va="center", fontsize=10)
ax.text(tx - 0.08, Z_F + 0.2, "US closes\nbefore TW opens", ha="right", va="center", fontsize=8, color="0.4")

h = [plt.Line2D([], [], color=GRAY, lw=1.1, label="Intra-layer edge"),
     plt.Line2D([], [], color=GREEN, lw=1.8, ls=(0, (5, 3)), label=r"ADR identity ($\alpha_j$)"),
     plt.Line2D([], [], color=BLUE, lw=0.9, label=r"Market factor ($\gamma_j$)"),
     plt.Line2D([], [], color=PURPLE, lw=1.8, ls=(0, (1, 2)), label=r"Residual coupling ($B_{ij}$)")]
ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=9.5)
ax.set_xlim(-1.6, 3.5); ax.set_ylim(-0.35, 2.75); ax.set_aspect("equal"); ax.axis("off")
fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "system_model.svg", bbox_inches="tight")
fig.savefig(OUT / "system_model.png", dpi=220, bbox_inches="tight")
print(OUT)
