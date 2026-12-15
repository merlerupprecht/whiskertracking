"""
Detects whisker tips in every frame and for both sides of the face. Moving pixels are found by frame differencing, thin and elongated components that reach the face are kept as whiskers, and the outermost pixel of each component is taken as its tip. 
Besides the tip coordinates, the file computes a quality score of the tracking and writes the plots and an optional overlay video.
"""
import os
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch
from . import io

SIDES = ("left", "right")

def filter_by_grid_density(points, bin_size=10, min_hits=100):
    '''
    This function divides the image into 10x10 grid cells and keeps only points that lie in cells with at least 100 hits.
    '''
    if len(points) == 0:
        return points
    grid_coords = np.floor(points / bin_size).astype(int)
    _, inverse_idx, counts = np.unique(grid_coords, axis=0, return_inverse=True, return_counts=True)
    return points[counts[inverse_idx.ravel()] >= min_hits]

class WhiskerTracker:
    def __init__(self, cfg):
        '''
        This function reads the whisker parameters and ROIs from the config and creates a CLAHE contrast enhancer.
        '''
        self.cfg = cfg
        self.p = cfg.whisker
        r = cfg.rois.whisker
        self.roi_y = tuple(r.y)
        self.roi_x = {"left": tuple(r.left_x), "right": tuple(r.right_x)}
        self.clahe = cv2.createCLAHE(clipLimit=self.p.clahe_clip, tileGridSize=(self.p.clahe_tile, self.p.clahe_tile))

    def crop(self, frame, side):
        '''
        This function cuts out the ROIs.
        '''
        (y0, y1), (x0, x1) = self.roi_y, self.roi_x[side]
        return frame[y0:y1, x0:x1]

    def enhanced_gray(self, crop_bgr):
        '''
        This function does converts frame to gray-scale, enhances local contrast and smooths it with a 3x3 Gaussian filter.
        '''
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(self.clahe.apply(gray), (3, 3), 0)

    def motion_mask(self, prev_gray, curr_gray):
        '''
        This function computes the abs. diff. between 2 consecutive frames and marks all pixels above 6 as moving (white).
        '''
        diff = cv2.absdiff(curr_gray, prev_gray)
        _, mask = cv2.threshold(diff, self.p.motion_threshold, 255, cv2.THRESH_BINARY)
        return mask

    def outer_tip_envelope(self, mask, side):
        '''
        This function bridges small gaps in the motion mask and keeps only thin, elongated components that reach the inner margin near the face. 
        Returns one tip per component (its outermost pixel), the cleaned mask, and the convex outer envelope through the tips.
        '''
        h, w = mask.shape
        kernel = np.ones((3, self.p.max_gap * 2 + 1), np.uint8)
        bridged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
        tips, clean = [], np.zeros_like(mask)
        for lab in range(1, n):
            area = stats[lab, cv2.CC_STAT_AREA]
            w_comp, h_comp = stats[lab, cv2.CC_STAT_WIDTH], stats[lab, cv2.CC_STAT_HEIGHT]
            if area < self.p.min_area:
                continue
            if area / max(w_comp, 1) > self.p.max_component_thickness:
                continue
            if w_comp < h_comp * self.p.min_aspect_ratio:
                continue
            ys, xs = np.where(labels == lab)
            reaches = np.max(xs) >= (w - self.p.inner_margin) if side == "left" else np.min(xs) <= self.p.inner_margin
            if not reaches:
                continue
            comp = (labels == lab) & (mask > 0)
            clean[comp] = 255
            ry, rx = np.where(comp)
            if len(rx) > 0:
                i = np.argmin(rx) if side == "left" else np.argmax(rx)
                tips.append((rx[i], ry[i]))
        if len(tips) < 2:
            return None, clean, tips
        tips.sort(key=lambda q: q[1])
        hull = []                                                   
        for q in tips:
            while len(hull) >= 2:
                p1, p2 = hull[-2], hull[-1]
                cross = (p2[0] - p1[0]) * (q[1] - p1[1]) - (p2[1] - p1[1]) * (q[0] - p1[0])
                if (side == "left" and cross >= 0) or (side == "right" and cross <= 0):
                    hull.pop()
                else:
                    break
            hull.append(q)
        return np.array(hull, dtype=np.int32), clean, tips


    def run(self, video_path, out_dir):
        '''
        This function processes the whole video: detects tips per frame and side and discards frames whose white pixel ratio is too high (> 4%). 
        Writes the outputs switched on in OUTPUTS and returns the path of the tips CSV.
        '''
        t_start = time.perf_counter()
        info = io.video_info(video_path)
        outputs, colors = self.cfg.outputs, self.cfg.colors
        writer = io.video_writer(os.path.join(out_dir, "tips_envelope_video.mp4"), info["fps"], info["width"],
                                 info["height"]) if outputs.whisker_video else None
        rows, ratios = [], {s: [] for s in SIDES}
        pts = {s: [] for s in SIDES}
        dropped = {"left": 0, "right": 0, "any": 0}
        prev, first_frame, n_proc = None, None, 0

        for idx, frame in io.iter_frames(video_path):
            gray = {s: self.enhanced_gray(self.crop(frame, s)) for s in SIDES}
            if prev is None:                                         
                prev, first_frame = gray, frame
                if writer is not None:
                    writer.write(frame)
                continue
            n_proc += 1
            out_frame = frame.copy() if writer is not None else None
            bad = False
            for s in SIDES:
                raw = self.motion_mask(prev[s], gray[s])
                line, clean, tips = self.outer_tip_envelope(raw, s)
                ratio = np.count_nonzero(clean) / clean.size         
                ratios[s].append(ratio * 100)
                ok = ratio <= self.p.max_white_ratio
                (x0, _), y0 = self.roi_x[s], self.roi_y[0]
                if ok:
                    for k, (tx, ty) in enumerate(tips):
                        rows.append((idx, s, k, tx + x0, ty + y0))
                        pts[s].append((tx + x0, ty + y0))
                else:
                    dropped[s] += 1
                    bad = True
                    line, clean = None, np.zeros_like(raw)
                if out_frame is not None:
                    self.crop(out_frame, s)[clean > 0] = colors.whisker_overlay
                    if line is not None:
                        cv2.polylines(out_frame, [line + np.array([x0, y0], np.int32)], isClosed=False, color=tuple(colors.envelope), thickness=2)
            dropped["any"] += bad
            if writer is not None:
                writer.write(out_frame)
            prev = gray
        if writer is not None:
            writer.release()

        tips_df = pd.DataFrame(rows, columns=["frame", "side", "tip_index", "x_global", "y_global"])
        csv_path = None
        if outputs.tips_csv:
            csv_path = io.write_csv(tips_df, os.path.join(out_dir, "tips_coordinates.csv"))
        if outputs.tip_distribution_plot:
            self.save_tip_plot(os.path.join(out_dir, "filtered_tip_distribution.png"), pts, info, first_frame, video_path)
        if outputs.white_pixel_ratio_plot:
            self.save_ratio_plot(os.path.join(out_dir, "white_pixel_ratio.png"), ratios, video_path)
        if outputs.whisker_run_info:
            scores = score_run(tips_df, n_proc + 1, info["fps"], tuple(self.p.score_band_hz), tuple(self.p.score_n_tips))
            self.save_run_info(os.path.join(out_dir, "run_info.txt"), video_path, info, n_proc, dropped, scores,
                               time.perf_counter() - t_start)
        return csv_path

    def save_tip_plot(self, path, pts, info, bg_frame, video_path):
        '''
        This function saves a plot of all tip positions of the video after the grid density filter, on top of the first frame.
        '''
        g = self.cfg.grid_filter
        fig, ax = plt.subplots(figsize=(10 * info["width"] / info["height"], 10))
        if bg_frame is not None:
            ax.imshow(cv2.cvtColor(bg_frame, cv2.COLOR_BGR2GRAY), cmap="gray", alpha=0.5,
                      extent=[0, info["width"], info["height"], 0], aspect="equal", zorder=0)
        for s, col in (("left", "royalblue"), ("right", "darkorange")):
            p = filter_by_grid_density(np.array(pts[s], np.float32).reshape(-1, 2), g.bin_size, g.min_hits)
            if len(p):
                ax.scatter(p[:, 0], p[:, 1], s=4, color=col, alpha=0.35, label=f"{s.capitalize()} points")
        ax.set_xlim(0, info["width"])
        ax.set_ylim(info["height"], 0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"Filtered whisker tip distribution – {io.video_name(video_path)}")
        ax.set_xlabel("x coordinate (pixel)")
        ax.set_ylabel("y coordinate (pixel)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper center", markerscale=3)
        plt.tight_layout()
        plt.savefig(path, dpi=200)
        plt.close()

    def save_ratio_plot(self, path, ratios, video_path):
        '''
        This function saves a plot of the white pixel ratio per frame for both sides.
        '''
        plt.figure(figsize=(14, 5))
        plt.plot(ratios["left"], label="ROI Left", color="royalblue", alpha=0.8, linewidth=1)
        plt.plot(ratios["right"], label="ROI Right", color="darkorange", alpha=0.8, linewidth=1)
        th = self.p.max_white_ratio * 100
        plt.axhline(y=th, color="red", linestyle="--", linewidth=1.5, label=f"Threshold ({th:.1f} %)")
        plt.title(f"White pixel ratio – {io.video_name(video_path)}")
        plt.xlabel("Frame")
        plt.ylabel("Amount of white pixels (%)")
        plt.legend(loc="upper right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()

    def save_run_info(self, path, video_path, info, n_proc, dropped, scores, seconds):
        '''
        This function writes a text file with the run info.
        '''
        pct = lambda k: 100 * dropped[k] / n_proc if n_proc else 0.0
        L, R = scores["left"], scores["right"]
        lines = [
            "WHISKER TRACKING RUN", "",
            f"Input video:  {video_path}",
            f"Resolution:   {info['width']} x {info['height']} px, {info['fps']:.2f} fps, {info['n_frames']} frames",
            f"Processing:   {seconds:.1f} s",
            "", "Parameters (params.py -> class WHISKER):",
            *[f"  {k}: {v}" for k, v in self.p.items()],
            f"  roi_y: {self.roi_y}, roi_left_x: {self.roi_x['left']}, roi_right_x: {self.roi_x['right']}",
            "", f"Dropped frames (white pixel ratio): left {dropped['left']} ({pct('left'):.2f} %), "
                f"right {dropped['right']} ({pct('right'):.2f} %), any {dropped['any']} ({pct('any'):.2f} %)",
            "", "Quality score (left / right):",
            *[f"  {k:7s} {scores[k]:.4f}  ({L[k]:.4f} / {R[k]:.4f})" for k in ("total", "detect", "count", "smooth", "period")],
        ]
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

def side_signal(df, side, n_frames):
    '''
    This function returns the position of the outermost tip per frame for one side (NaN for frames without tips). Used to compute the quality score.
    '''
    d = df[(df.side == side) & (df.frame < n_frames)]
    sig = np.full(n_frames, np.nan)
    if not d.empty:
        agg = d.groupby("frame")["x_global"].min() if side == "left" else d.groupby("frame")["x_global"].max()
        sig[agg.index.values] = agg.values
    return sig

def score_side(df, side, n_frames, fps, band=(3, 25), n_expected=(2, 10)):
    '''
    This function computes the 4 subscores of the quality score, for one side.
    '''
    d = df[df.side == side]
    frames_with = d.groupby("frame").size()
    detect = len(frames_with) / max(n_frames, 1)
    count_ok = ((frames_with >= n_expected[0]) & (frames_with <= n_expected[1])).sum() / max(n_frames, 1)
    sig = side_signal(df, side, n_frames)
    ok = ~np.isnan(sig)
    if ok.sum() < 15 or detect < 0.05:
        return dict(detect=detect, smooth=0.0, period=0.0, count=count_ok, total=0.0)
    idx = np.arange(len(sig))
    sig_i = np.interp(idx, idx[ok], sig[ok])
    span = np.nanpercentile(sig, 95) - np.nanpercentile(sig, 5) + 1e-6
    diffs = np.abs(np.diff(sig))
    diffs = diffs[~np.isnan(diffs)]
    smooth = float(np.exp(-5.0 * np.median(diffs) / span)) if len(diffs) >= 5 else 0.0
    high = min(band[1], 0.45 * fps)
    if high <= band[0]:
        period = 0.0
    else:
        f, p = welch(sig_i - sig_i.mean(), fs=fps, nperseg=min(256, len(sig_i)))
        period = float(p[(f >= band[0]) & (f <= high)].sum() / (p.sum() + 1e-12))
    total = float(detect * (smooth + period + count_ok) / 3)
    return dict(detect=detect, smooth=smooth, period=period, count=count_ok, total=total)

def score_run(df, n_frames, fps, band=(3, 25), n_expected=(2, 10)):
    '''
    This function computes the quality score for both sides and averages them. Returns the averaged score and the scores of each side.
    '''
    L = score_side(df, "left", n_frames, fps, band, n_expected)
    R = score_side(df, "right", n_frames, fps, band, n_expected)
    out = {k: (L[k] + R[k]) / 2.0 for k in L}
    out.update(left=L, right=R)
    return out