import os
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

p = argparse.ArgumentParser()
p.add_argument("pairs_csv")
p.add_argument("--block", default="all", choices=["all", "tune", "test"])
p.add_argument("--width", type=float, default=3.3)
p.add_argument("--out", default=None)
a = p.parse_args()

ORANGE, GREY, BLACK = "#E69F00", "#999999", "#1A1A1A"
mpl.rcParams.update({
   "font.family": "sans-serif",
   "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
   "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
   "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
   "xtick.major.size": 3, "ytick.major.size": 3, "xtick.direction": "out", "ytick.direction": "out",
   "axes.spines.top": False, "axes.spines.right": False,
   "axes.edgecolor": BLACK, "text.color": BLACK, "axes.labelcolor": BLACK, "xtick.color": BLACK, "ytick.color": BLACK,
   "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",   # editable text in Illustrator / Inkscape
})

df = pd.read_csv(a.pairs_csv)
d = df[df.block == a.block] if "block" in df.columns else df
x, y = d["score"].to_numpy(float), d["F1"].to_numpy(float)
rho, pval = spearmanr(x, y)
n = len(d)

fig, ax = plt.subplots(figsize=(a.width, a.width * 0.9))

k, c = np.polyfit(x, y, 1)
xx = np.linspace(x.min(), x.max(), 50)
ax.plot(xx, k * xx + c, color=GREY, lw=0.8, ls="--", zorder=1)

ax.scatter(x, y, s=18, color=ORANGE, edgecolor="white", linewidth=0.4, zorder=3)

p_txt = "p < 0.001" if pval < 0.001 else f"p = {pval:.3f}"
ax.text(0.03, 0.97, f"Spearman ρ = {rho:.2f}\n{p_txt}, n = {n}", transform=ax.transAxes, ha="left", va="top")

ax.set_xlabel("Quality score")
ax.set_ylabel("F1 (vs. hand labels)")
pad_x, pad_y = 0.05 * np.ptp(x) + 1e-3, 0.05 * np.ptp(y) + 1e-3
ax.set_xlim(x.min() - pad_x, x.max() + pad_x)
ax.set_ylim(max(0, y.min() - pad_y), min(1, y.max() + pad_y))
ax.spines["left"].set_position(("outward", 3))
ax.spines["bottom"].set_position(("outward", 3))
fig.tight_layout()

out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.pairs_csv)), f"score_vs_f1_paper_{a.block}")
for ext in ("pdf", "svg"):
   fig.savefig(f"{out}.{ext}", bbox_inches="tight", pad_inches=0.03)   # nothing cut off at the border
fig.savefig(f"{out}.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
plt.close(fig)
print(f"Spearman rho = {rho:.3f}, p = {pval:.4g}, n = {n}")
print(f"Saved: {out}.pdf / .svg / .png")