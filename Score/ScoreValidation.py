import os
import glob
import fnmatch
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from scipy.signal import welch
from scipy.stats import spearmanr

p = argparse.ArgumentParser()
p.add_argument("runs_folder", help="folder with one subfolder per parameter set")
p.add_argument("--tracker_pattern", default="tips_coordinates*.csv", help="file name of the tracker CSV")
p.add_argument("--labels", default=None, help="path to the ground truth CSV (one file for all runs)")
p.add_argument("--labels_pattern", default=None, help="file name of the ground truth CSV (default: the other CSV)")
p.add_argument("--offset", type=int, default=0, help="added to tracker frame numbers (cut video: original number of its frame 0)")
p.add_argument("--fps", type=float, default=200.0)
p.add_argument("--radius", type=float, default=10.0, help="max. distance (px) for a correct tip")
p.add_argument("--n_tips", type=int, nargs=2, default=(2, 10), help="plausible tips per side and frame")
p.add_argument("--out", default=None, help="output folder (default: runs_folder)")
a = p.parse_args()
out = a.out or a.runs_folder
os.makedirs(out, exist_ok=True)
OUTPUT_FILES = {"score_f1_pairs.csv", "score_f1_correlation.csv"}


def load(path, offset=0):
   d = pd.read_csv(path)
   d.columns = d.columns.str.strip()
   d["side"] = d["side"].astype(str).str.strip().str.lower()
   d["frame"] = d["frame"].astype(int) + offset
   return d


# ---------- F1 ----------
def f1_block(det, lab, f0, f1):
   tp = fp = fn = 0
   for side in ("left", "right"):
       D_all = {f: g[["x_global", "y_global"]].to_numpy(float) for f, g in det[det.side == side].groupby("frame")}
       G_all = {f: g[["x_global", "y_global"]].to_numpy(float) for f, g in lab[lab.side == side].groupby("frame")}
       for f in range(f0, f1):
           D = D_all.get(f, np.empty((0, 2)))
           G = G_all.get(f, np.empty((0, 2)))
           if len(D) and len(G):
               cost = np.linalg.norm(D[:, None] - G[None, :], axis=2)
               r, c = linear_sum_assignment(cost)
               hit = int((cost[r, c] <= a.radius).sum())
               tp += hit
               fp += len(D) - hit
               fn += len(G) - hit
           else:
               fp += len(D)
               fn += len(G)
   prec = tp / max(tp + fp, 1)
   rec = tp / max(tp + fn, 1)
   return dict(TP=tp, FP=fp, FN=fn, precision=prec, recall=rec, F1=2 * prec * rec / max(prec + rec, 1e-12))


# ---------- quality score (same as tracking script) ----------
def score_side(d, side, n, band=(3, 25)):
   d = d[d.side == side]
   per_frame = d.groupby("frame").size()
   detect = len(per_frame) / n
   count = ((per_frame >= a.n_tips[0]) & (per_frame <= a.n_tips[1])).sum() / n
   agg = d.groupby("frame")["x_global"].min() if side == "left" else d.groupby("frame")["x_global"].max()
   sig = np.full(n, np.nan)
   sig[agg.index.values] = agg.values
   ok = ~np.isnan(sig)
   if ok.sum() < 15:
       return dict(detect=detect, count=count, smooth=0.0, period=0.0, score=0.0)
   span = np.nanpercentile(sig, 95) - np.nanpercentile(sig, 5) + 1e-6
   jumps = np.abs(np.diff(sig))
   jumps = jumps[~np.isnan(jumps)]
   smooth = float(np.exp(-5 * np.median(jumps) / span)) if len(jumps) >= 5 else 0.0
   idx = np.arange(n)
   sig_i = np.interp(idx, idx[ok], sig[ok])
   f, pw = welch(sig_i - sig_i.mean(), fs=a.fps, nperseg=min(256, n))
   period = float(pw[(f >= band[0]) & (f <= min(band[1], 0.45 * a.fps))].sum() / (pw.sum() + 1e-12))
   return dict(detect=detect, count=count, smooth=smooth, period=period, score=detect * (count + smooth + period) / 3)


def score_block(df, f0, f1):
   d = df[(df.frame >= f0) & (df.frame < f1)].copy()
   d["frame"] -= f0                                  # block starts at 0
   L, R = score_side(d, "left", f1 - f0), score_side(d, "right", f1 - f0)
   return {k: (L[k] + R[k]) / 2 for k in L}


# ---------- all runs ----------
rows = []
lab_fixed = load(a.labels) if a.labels else None
for folder in sorted(x for x in glob.glob(os.path.join(a.runs_folder, "*")) if os.path.isdir(x)):
   run = os.path.basename(folder)
   csvs = [f for f in glob.glob(os.path.join(folder, "*.csv")) if os.path.basename(f) not in OUTPUT_FILES]
   trk = [f for f in csvs if fnmatch.fnmatch(os.path.basename(f), a.tracker_pattern)]
   if a.labels:
       labs = [a.labels]
   elif a.labels_pattern:
       labs = [f for f in csvs if fnmatch.fnmatch(os.path.basename(f), a.labels_pattern)]
   else:
       labs = [f for f in csvs if f not in trk]
   if len(trk) != 1 or len(labs) != 1:
       print(f"SKIP {run}: found tracker {[os.path.basename(f) for f in trk]}, labels {[os.path.basename(f) for f in labs]}")
       continue

   lab = lab_fixed if lab_fixed is not None else load(labs[0])
   det = load(trk[0], a.offset)
   f0, f1 = lab.frame.min(), lab.frame.max() + 1           # labelled frames
   mid = f0 + (f1 - f0) // 2
   for block, (b0, b1) in (("all", (f0, f1)), ("tune", (f0, mid)), ("test", (mid, f1))):
       r = dict(run=run, block=block, first_frame=b0, last_frame=b1 - 1)
       r.update(f1_block(det, lab, b0, b1))
       r.update(score_block(det, b0, b1))
       r["score_labels"] = score_block(lab, b0, b1)["score"]   # reference: score of the ground truth
       rows.append(r)
   s = rows[-3]
   print(f"{run:30s} F1 {s['F1']:.3f}  score {s['score']:.3f}  (frames {f0}-{f1 - 1})")

if not rows:
   raise SystemExit("No runs found.")
res = pd.DataFrame(rows)
res.to_csv(os.path.join(out, "score_f1_pairs.csv"), index=False, float_format="%.4f")

# ---------- correlation ----------
corr = []
for block in ("all", "tune", "test"):
   r = res[res.block == block]
   rho, pval = spearmanr(r["score"], r["F1"]) if len(r) >= 3 else (np.nan, np.nan)
   best = r.loc[r["score"].idxmax()]
   corr.append(dict(block=block, n_runs=len(r), spearman_rho=rho, p_value=pval,
                    best_score_run=best["run"], best_score_F1=best["F1"], max_F1=r["F1"].max()))
corr = pd.DataFrame(corr)
corr.to_csv(os.path.join(out, "score_f1_correlation.csv"), index=False, float_format="%.4f")
print("\n" + corr.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# ---------- plot ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
for ax, block in zip(axes, ("all", "tune", "test")):
   r = res[res.block == block]
   c = corr[corr.block == block].iloc[0]
   ax.scatter(r["score"], r["F1"], color="tab:orange")
   ax.set_title(f"{block}: Spearman rho = {c.spearman_rho:.2f} (p = {c.p_value:.3f}, n = {c.n_runs})", fontsize=10)
   ax.set_xlabel("quality score")
   ax.grid(True, alpha=0.3)
axes[0].set_ylabel("F1")
plt.tight_layout()
plt.savefig(os.path.join(out, "score_vs_f1.png"), dpi=150)
plt.close()
print(f"\nSaved in {out}: score_f1_pairs.csv, score_f1_correlation.csv, score_vs_f1.png")