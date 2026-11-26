import os
import glob
import re
import pandas as pd
import matplotlib.pyplot as plt

OUTPUT_ROOT = "Data/Tests/Cluster/Results2611/output"
MOUSE_FILTER = "OPI2757_20261026_1535_S2_B2"
SAVE_PLOT = f"parameter_scatter_{MOUSE_FILTER or 'all'}.png"


records = []

for txt_path in glob.glob(os.path.join(OUTPUT_ROOT, "**", "run_info.txt"), recursive=True):
    if MOUSE_FILTER and MOUSE_FILTER not in txt_path:
        continue

    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    # Parameter aus dem Text oder Ordnernamen (z.B. th8_gap25_...) auslesen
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
        "detect": extract_average_metric("detect"),
        "smooth": extract_average_metric("smooth"),
        "period": extract_average_metric("period"),
        "count_ok": extract_average_metric("count_ok"),
        "spatial_coherence": extract_average_metric("spatial_coherence"),
    })

df = pd.DataFrame(records)
if df.empty:
    raise ValueError(f"Found nothing in '{MOUSE_FILTER}'")


metrics = [
    ("overall", "Overall score"),
    ("detect", "Subscore: detect (Avg)"),
    ("smooth", "Subscore: smooth (Avg)"),
    ("period", "Subscore: period 5–25 Hz (Avg)"),
    ("count_ok", "Subscore: plausible tip count (Avg)"),
    ("spatial_coherence", "Subscore: spatial_coherence (Avg)"),
]

metrics = [(col, title) for col, title in metrics if col in df.columns and df[col].notna().any()]

fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
axes = axes.flatten()

for idx, (col, title) in enumerate(metrics):
    ax = axes[idx]
    sc = ax.scatter(
        df["motion_threshold"],
        df["max_gap"],
        c=df[col],
        cmap="viridis",
        s=260,
        edgecolors="black",
        linewidths=0.8,
        vmin=0.0,
        vmax=1.0,
    )

    for _, row in df.iterrows():
        ax.annotate(
            f"{row[col]:.2f}",
            (row["motion_threshold"], row["max_gap"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8.5,
            fontweight="bold" if col == "overall" else "normal",
        )

    best_row = df.loc[df[col].idxmax()]
    ax.scatter(
        best_row["motion_threshold"],
        best_row["max_gap"],
        s=420,
        facecolors="none",
        edgecolors="red",
        linewidths=2.0,
    )

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("motion_threshold (-th)")
    ax.set_ylabel("max_gap (-gap)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.margins(0.18)

    cbar = fig.colorbar(sc, ax=ax, shrink=0.85)
    cbar.set_label("Score (0–1)")

for j in range(len(metrics), len(axes)):
    axes[j].axis("off")

fig.suptitle(
    f"motion_threshold vs. max_gap | Mouse: {MOUSE_FILTER or 'Alle'}",
    fontsize=14,
    fontweight="bold",
)
plt.savefig(SAVE_PLOT, dpi=200)
plt.show()
print(f"Scatter plot saved: {SAVE_PLOT}")