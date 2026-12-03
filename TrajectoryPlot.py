import os
import numpy as np
import csv
import argparse
import matplotlib.pyplot as plt
import matplotlib.patches as patches

parser = argparse.ArgumentParser()
parser.add_argument("--csv", type=str, required=True)
parser.add_argument("--output_folder", type=str, default=None)
parser.add_argument("--width", type=int, default=1440)
parser.add_argument("--height", type=int, default=1080)
parser.add_argument("--bin_size", type=int, default=10)
parser.add_argument("--min_hits", type=int, default=100)

args = parser.parse_args()

csv_path = args.csv
output_folder = args.output_folder if args.output_folder else os.path.dirname(csv_path)
if output_folder:
    os.makedirs(output_folder, exist_ok=True)

base_name = os.path.splitext(os.path.basename(csv_path))[0]
plot_path = os.path.join(output_folder, f"filtered_tip_distribution_{base_name}.png")

ROI_LEFT_Y = (240, 820)
ROI_LEFT_X = (0, 360)
ROI_RIGHT_Y = (240, 820)
ROI_RIGHT_X = (1080, 1440)

def filter_by_grid_density(points, bin_size = 10, min_hits = 5):
    if len(points) == 0:
        return points
    grid_coords = np.floor(points / bin_size).astype(int)
    _, inverse_idx, counts = np.unique(grid_coords, axis = 0, return_inverse = True, return_counts = True)
    return points[counts[inverse_idx] >= min_hits]

pts_left = []
pts_right = []

with open(csv_path, mode="r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        x = float(row["x_global"])
        y = float(row["y_global"])
        if row["side"] == "left":
            pts_left.append([x, y])
        elif row["side"] == "right":
            pts_right.append([x, y])

pts_left = np.array(pts_left, dtype=np.float32) if pts_left else np.empty((0, 2), dtype=np.float32)
pts_right = np.array(pts_right, dtype=np.float32) if pts_right else np.empty((0, 2), dtype=np.float32)

pts_left_clean = filter_by_grid_density(pts_left, bin_size=args.bin_size, min_hits=args.min_hits)
pts_right_clean = filter_by_grid_density(pts_right, bin_size=args.bin_size, min_hits=args.min_hits)

aspect_ratio = args.width / args.height
fig, ax = plt.subplots(figsize=(10 * aspect_ratio, 10))

if len(pts_left_clean) > 0:
    ax.scatter(pts_left_clean[:, 0], pts_left_clean[:, 1], s=4, color="royalblue", alpha=0.35, label="Left points")

if len(pts_right_clean) > 0:
    ax.scatter(pts_right_clean[:, 0], pts_right_clean[:, 1], s=4, color="darkorange", alpha=0.35, label="Right points")

ax.set_xlim(0, args.width)
ax.set_ylim(0, args.height)
ax.invert_yaxis()
ax.set_aspect("equal", adjustable="box")

ax.set_title(f"Filtered whisker tip dirstribution – {base_name}")
ax.set_xlabel("x coordinate (Pixel)")
ax.set_ylabel("y coordinate (Pixel)")
ax.grid(True, alpha=0.25)
ax.legend(loc="upper center", markerscale=3)

plt.tight_layout()
plt.savefig(plot_path, dpi=200)
plt.close()

print(f"Plot saved: {plot_path}")