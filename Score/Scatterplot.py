import os
import glob
import re
import pandas as pd
import matplotlib.pyplot as plt


OUTPUT_ROOT = "Data/Tests/Cluster/Results2611/output"
MOUSE_FILTER = "OPI2756_20261026_1145_S1_B1"
SAVE_PLOT = f"parameter_scatter_{MOUSE_FILTER or 'all'}.png"


records = []

for txt_path in glob.glob(os.path.join(OUTPUT_ROOT, "**", "run_info.txt"), recursive=True):
   if MOUSE_FILTER and MOUSE_FILTER not in txt_path:
       continue

   with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
       text = f.read()

   th_match = re.search(r"(?:Motion\s*Threshold|motion_threshold)\s*[:=]\s*([0-9.]+)", text, re.IGNORECASE)
   gap_match = re.search(r"(?:Max\s*Gap|max_gap)\s*[:=]\s*([0-9.]+)", text, re.IGNORECASE)

   if not th_match or not gap_match:
       folder_match = re.search(r"th([0-9.]+)_gap([0-9.]+)", txt_path)
       if not folder_match:
           continue
       th_val = float(folder_match.group(1))
       gap_val = float(folder_match.group(2))
   else:
       th_val = float(th_match.group(1))
       gap_val = float(gap_match.group(1))

   def extract_average_metric(metric_name):
       match = re.search(rf"\b{metric_name}\b\s*[:=]\s*([0-9.]+)", text, re.IGNORECASE)
       return float(match.group(1)) if match else None

   overall_match = re.search(r"OVERALL\s*SCORE\s*[:=]\s*([0-9.]+)", text, re.IGNORECASE)
   if not overall_match:
       continue

   records.append({
       "motion_threshold": th_val,
       "max_gap": gap_val,
       "overall": float(overall_match.group(1)),
       "detect": extract_average_metric("Detection rate"),
       "smooth": extract_average_metric("Temporal smoothness"),
       "period": extract_average_metric("Periodicity of whisking"),
       "count_ok": extract_average_metric("Plausible tip count"),
   })

df = pd.DataFrame(records)
if df.empty:
   raise ValueError(f"Keine passenden run_info.txt Dateien für Filter '{MOUSE_FILTER}' gefunden!")

df = df.groupby(["motion_threshold", "max_gap"], as_index=False).mean()


metrics = [
   ("overall", "Overall Score"),
   ("detect", "Detect"),
   ("smooth", "Smooth"),
   ("period", "Period (5–25 Hz)"),
   ("count_ok", "Tip count"),
]

fig, axes = plt.subplots(1, 5, figsize=(16, 3.2), sharey=True, constrained_layout=True)

for idx, (col, title) in enumerate(metrics):
   ax = axes[idx]
   max_val = df[col].max()

   sc = ax.scatter(
       df["motion_threshold"],
       df["max_gap"],
       c=df[col],
       cmap="Greys",
       s=10,
       edgecolors="black",
       linewidths=0.7,
       vmin=0.0,
       vmax=1.0,
       zorder=3,
   )

   for _, row in df.iterrows():
       is_max = row[col] == max_val
       ax.annotate(
           f"{row[col]:.4f}",
           (row["motion_threshold"], row["max_gap"]),
           textcoords="offset points",
           xytext=(0, 6),
           ha="center",
           fontsize=7.5,
           color="red" if is_max else "black",
           fontweight="bold" if (is_max or col == "overall") else "normal",
       )

   ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
   ax.set_xlabel("motion_threshold", fontsize=8.5)
   if idx == 0:
       ax.set_ylabel("max_gap", fontsize=8.5)

   ax.tick_params(labelsize=8)
   ax.spines["top"].set_visible(False)
   ax.spines["right"].set_visible(False)
   ax.grid(True, linestyle=":", color="#CCCCCC", linewidth=0.6, zorder=0)
   ax.margins(0.18)

cbar = fig.colorbar(sc, ax=axes, shrink=0.78, pad=0.015, aspect=20)
cbar.set_label("Score", fontsize=8.5)
cbar.ax.tick_params(labelsize=8)

plt.savefig(SAVE_PLOT, dpi=300, bbox_inches="tight")
plt.show()
print(f"Plot gespeichert unter: {SAVE_PLOT}")