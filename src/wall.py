"""
Tracks the left and right wall as an edge per image row. The wall is treated as rigid: its shape is estimated once from clear frames, and only a horizontal offset is tracked per frame. 
Afterwards, static phases are set to a constant position and driving phases to a straight line. 
Image processing runs in batches on the GPU (CuPy) if available, otherwise on the CPU with OpenCV.
"""
import os
from collections import deque
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter, gaussian_filter1d
from . import io

SIDES = ("left", "right")
GAMMA = (np.sqrt(np.arange(256) / 255.0) * 255).astype(np.uint8)      
K5 = cv2.getGaussianKernel(5, 0).ravel()                              
K3 = cv2.getGaussianKernel(3, 0).ravel()                             
KX2 = cv2.getGaussianKernel(13, 2).ravel()                           
KY4 = cv2.getGaussianKernel(25, 4).ravel()                           
ELLIPSE7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def select_backend(device="auto"):
    '''
    This function chooses between gpu and cpu. With "auto" the gpu is used if CuPy and a working Nvidia gpu are available, otherwise the cpu. 
    "cpu" forces the cpu, and "cuda" stops with an error if no gpu can be used.
    '''
    if device != "cpu":
        try:
            import cupy as cp
            import cupyx.scipy.ndimage as cndi
            cp.zeros(1).sum()                                         
            name = cp.cuda.runtime.getDeviceProperties(0)["name"]
            name = name.decode() if isinstance(name, bytes) else name
            return cp, cndi, f"CUDA (CuPy {cp.__version__}, {name})"
        except Exception as e:
            if device == "cuda":
                raise RuntimeError(f"device: cuda requested, but CUDA is not usable ({e})") from e
            print(f"CUDA not available ({type(e).__name__}) -> CPU")
    import scipy.ndimage as sndi
    return np, sndi, "CPU (OpenCV)"

def to_cpu(a):
    '''
    This function copies an array from gpu memory back to normal memory. Arrays that are already on the cpu are returned unchanged.
    '''
    return a.get() if hasattr(a, "get") else a

class WallTracker:
    '''
    This class tracks both walls in a whole video using the parameters from the config.
    '''
    def __init__(self, cfg):
        '''
        This function reads the wall parameters and ROIs from the config and selects the gpu or cpu backend.
        '''
        self.cfg = cfg
        self.p = cfg.wall
        r = cfg.rois.wall
        self.roi_y = tuple(r.y)
        self.roi_x = {"left": tuple(r.left_x), "right": tuple(r.right_x)}
        self.ys = np.arange(*self.roi_y)
        self.xp, self.ndi, self.backend = select_backend(cfg.compute.device)
        self.gpu = self.xp is not np
        self.gamma = self.xp.asarray(GAMMA)

    @staticmethod
    def _per_frame(fn, img):
        '''
        This function applies an OpenCV function to every frame of a batch separately (cpu only).
        '''
        return np.stack([fn(np.ascontiguousarray(im)) for im in img])

    def gray(self, bgr):
        '''
        This function converts a batch of colour frames to grayscale with the same formula as OpenCV, on gpu or cpu.
        '''
        xp = self.xp
        b, g, r = (bgr[..., k].astype(xp.int32) for k in range(3))           
        return ((b * 1868 + g * 9617 + r * 4899 + 8192) >> 14).astype(xp.uint8)

    def gauss(self, img, kx, ky):
        '''
        This function applies a Gaussian filter to a batch of frames.
        '''
        if not self.gpu:
            kxa, kya = np.asarray(kx, np.float64), np.asarray(ky, np.float64)
            return self._per_frame(lambda im: cv2.sepFilter2D(im, -1, kxa, kya, borderType=cv2.BORDER_REFLECT_101), img).astype(np.float32)
        xp = self.xp
        f = self.ndi.correlate1d(img.astype(xp.float32), xp.asarray(kx, dtype=xp.float32), axis=-1, mode="mirror")
        f = self.ndi.correlate1d(f, xp.asarray(ky, dtype=xp.float32), axis=-2, mode="mirror")
        return xp.clip(xp.floor(f + 0.5), 0, 255)

    def opening(self, img, kernel):
        '''
        Morphological opening which removes small bright structures such as whiskers.
        '''
        if not self.gpu:
            return self._per_frame(lambda im: cv2.morphologyEx(im, cv2.MORPH_OPEN, kernel), img)
        fp = self.xp.asarray(kernel.astype(bool))[None]
        return self.ndi.maximum_filter(self.ndi.minimum_filter(img, footprint=fp, mode="nearest"), footprint=fp, mode="nearest")

    def closing(self, img, kernel):
        '''
        Morphological closing which fills small dark gaps.
        '''
        if not self.gpu:
            return self._per_frame(lambda im: cv2.morphologyEx(im, cv2.MORPH_CLOSE, kernel), img)
        fp = self.xp.asarray(kernel.astype(bool))[None]
        return self.ndi.minimum_filter(self.ndi.maximum_filter(img, footprint=fp, mode="nearest"), footprint=fp, mode="nearest")

    def bright_edge(self, raw):
        '''
        This function finds the edge of a bright wall in every image row. 
        The edge is the inner end of the first bright band seen from the image border.
        '''
        xp, p = self.xp, self.p
        m = (self.gauss(raw, K5, K5) >= p.bright_th).astype(xp.uint8)
        m = self.opening(m, ELLIPSE7)                                        
        m = self.opening(m, np.ones((1, p.min_run), np.uint8)) > 0           
        has = m.any(axis=2)
        start = xp.argmax(m, axis=2)
        m = m | (xp.arange(m.shape[2])[None, None, :] < start[:, :, None])
        end = xp.where(m.all(axis=2), m.shape[2], xp.argmax(~m, axis=2))
        return xp.where(has, end - 1, xp.nan).astype(xp.float32)

    def gradient_edge(self, raw, mirror):
        '''
        This function finds the edge of a dark or bright wall in every row from the brightness gradient, after gamma correction and removal of thin whiskers. 
        The first step above GRAD_TH is refined to the strongest step within REFINE pixels. Rows that are too dark behind the edge are discarded.
        '''
        xp, p = self.xp, self.p
        k = np.ones((11, 3), np.uint8)                                      
        g = self.closing(self.opening(self.gamma[raw], k), k)
        if self.gpu:
            g = self.gauss(g, KX2, KY4).astype(xp.float32)
            level = xp.floor(self.ndi.uniform_filter(raw.astype(xp.float32), size=(1, 9, 30), mode="mirror") + 0.5)
        else:
            g = self._per_frame(lambda im: cv2.GaussianBlur(im, (0, 0), sigmaX=2, sigmaY=4), g).astype(np.float32)
            level = self._per_frame(lambda im: cv2.blur(im, (30, 9)), raw).astype(np.float32)
        if mirror:                                                           
            g, level = g[:, :, ::-1], level[:, :, ::-1]
        grad = xp.abs(g[:, :, 2 * p.step:] - g[:, :, :-2 * p.step])
        hit = grad > p.grad_th
        first = xp.argmax(hit, axis=2)
        win = xp.clip(first[:, :, None] + xp.arange(p.refine)[None, None, :], 0, grad.shape[2] - 1)
        best = xp.argmax(xp.take_along_axis(grad, win, axis=2), axis=2)
        dist = xp.take_along_axis(win, best[:, :, None], axis=2)[:, :, 0] + p.step
        inside = xp.take_along_axis(level, xp.clip(dist - 20, 0, None)[:, :, None], axis=2)[:, :, 0]
        return xp.where(hit.any(axis=2) & (inside > p.min_level), dist, xp.nan).astype(xp.float32)

    def detect_edges(self, frames, side):
        '''
        This function cuts out the wall region of one side and calls bright_edge or gradient_edge according to EDGE_MODE. 
        The result is the distance of the edge from the outer image border for every row.
        '''
        x0, x1 = self.roi_x[side]
        raw = self.gray(frames[:, :, x0:x1])
        if self.p.edge_mode[side] == "bright":
            d = self.bright_edge(raw if side == "left" else raw[:, :, ::-1])
        else:
            d = self.gradient_edge(raw, mirror=side == "right")
        return to_cpu(d)

    def motion(self, frames, prev_gray):
        '''
        This function finds the first moving pixel per row from the outer border, using the diff. to the previous frame. 
        Optional motion correction of the dark wall.
        '''
        xp = self.xp
        gray = self.gauss(self.gray(frames), K3, K3).astype(xp.int16)
        prevs = xp.concatenate([gray[:1] if prev_gray is None else prev_gray[None], gray[:-1]], axis=0)
        mov = xp.abs(gray - prevs) > self.p.motion_th
        if prev_gray is None:
            mov[0] = False
        out = {}
        for side in SIDES:
            x0, x1 = self.roi_x[side]
            m = mov[:, :, x0:x1] if side == "left" else mov[:, :, x0:x1][:, :, ::-1]
            out[side] = to_cpu(xp.where(m.any(axis=2), xp.argmax(m, axis=2), xp.nan).astype(xp.float16))
        return out, gray[-1]

    @staticmethod
    def remove_outliers(d):
        '''
        This function compares the edge of every row with a median profile and removes rows that deviate by more than 30 pixels.
        '''
        y = np.arange(len(d))
        ok = ~np.isnan(d)
        if ok.sum() < 20:
            return np.full_like(d, np.nan)
        coarse = median_filter(np.interp(y, y[ok], d[ok]), 61, mode="mirror")
        return np.where(np.abs(d - coarse) < 30, d, np.nan)

    @staticmethod
    def smooth(d):
        '''
        This function fills gaps in the edge profile by interpolation and smooths it along the rows with a median and a Gaussian filter.
        '''
        y = np.arange(len(d))
        ok = ~np.isnan(d)
        if ok.sum() < 20:
            return d
        lo, hi = y[ok].min(), y[ok].max()
        out = np.full_like(d, np.nan)
        out[lo:hi + 1] = gaussian_filter1d(median_filter(np.interp(y[lo:hi + 1], y[ok], d[ok]), 15, mode="nearest"), 3, mode="nearest")
        return out

    def to_x(self, d, side):
        '''
        This function converts the distance from the outer border into the x coordinate in the full image.
        '''
        x0, x1 = self.roi_x[side]
        return x0 + d if side == "left" else x1 - 1 - d

    def track(self, video_path):
        '''
        This function reads the video in batches, detects the edges and tracks each wall as a rigid shape plus an offset per frame. 
        The shape is estimated from up to SHAPE_FRAMES clear frames. Tracking restarts after START_FRAMES clear frames if the edge no longer matches.
        '''
        p = self.p
        S = {s: dict(shape=None, buf=[], offset=None, count=0, clear=deque(maxlen=p.start_frames), offsets=[], motion=[]) for s in SIDES}

        def step(st, d, rows_ok):
            '''
            This function updates the offset of one wall for one frame. If enough rows match the known shape, only the offset is shifted (and the shape refined). 
            Otherwise tracking is restarted from clear frames, and the wall is marked as absent if it leaves the image.
            '''
            o, sh = st["offset"], st["shape"]
            clear = rows_ok >= p.start_rows and np.nanmedian(d) >= p.min_width
            diff = d - (sh + o) if o is not None else np.full_like(d, np.nan)
            agree = np.abs(diff) <= p.max_jump
            if agree.mean() >= p.min_shift_rows:
                o = o + np.median(diff[agree])                                
                st["count"] = 0
                if clear and agree.mean() >= p.start_rows and len(st["buf"]) < p.shape_frames:
                    st["buf"].append(d - np.nanmedian(d))                     
                    st["shape"] = np.nanmedian(np.array(st["buf"]), axis=0)
            else:                                                             
                st["count"] = st["count"] + 1 if clear else 0
                st["clear"].append(d - np.nanmedian(d) if clear else None)
                if st["count"] >= p.start_frames:
                    if sh is None:
                        st["buf"] = list(st["clear"])
                        sh = st["shape"] = np.nanmedian(np.array(st["buf"]), axis=0)
                    if np.any(~np.isnan(d - sh)):
                        o = np.nanmedian(d - sh)
            if o is not None and o < p.min_width:
                o = None                                                    
            st["offset"] = o
            st["offsets"].append(np.nan if o is None else o)

        y0, y1 = self.roi_y
        prev_gray = None
        frames_iter = io.iter_frames(video_path)
        while True:
            batch = [f[y0:y1] for _, (_, f) in zip(range(self.cfg.compute.batch), frames_iter)]
            if not batch:
                break
            frames = self.xp.asarray(np.stack(batch))
            mdist, prev_gray = self.motion(frames, prev_gray)
            raw_d = {s: self.detect_edges(frames, s) for s in SIDES}
            for k in range(len(batch)):
                for s in SIDES:
                    d = self.remove_outliers(raw_d[s][k])
                    step(S[s], self.smooth(d), np.mean(~np.isnan(d)))
                    S[s]["motion"].append(mdist[s][k])
        return S

    def fit_line(self, off, s0, s1):
        '''
        This function fits a robust straight line to the wall offset within one driving phase. Returns 'None' if too few points remain.
        '''
        p = self.p
        t, y = np.arange(s0, s1), off[s0:s1]
        ok = ~np.isnan(y)
        if ok.sum() < p.min_drive:
            return None
        for _ in range(3):
            k, c = np.polyfit(t[ok], y[ok], 1)
            res = np.abs(y - (k * t + c))
            ok = ~np.isnan(y) & (res <= max(p.drive_tol, np.nanmedian(res[ok]) * 3))
            if ok.sum() < p.min_drive:
                return None
        return lambda tt: k * np.asarray(tt) + c

    def fix_static(self, off, motion_dist, shape, use_motion):
        '''
        This function post-processes the offset over time.
        '''
        p = self.p
        off = np.array(off, dtype=np.float64)
        final = off.copy()
        runs = np.flatnonzero(np.diff(np.r_[0, (~np.isnan(off)).astype(int), 0]))
        for a, b in zip(runs[::2], runs[1::2]):                              
            seg = median_filter(off[a:b], p.move_win, mode="nearest")
            h = p.move_win // 2
            phases, t = [], 0
            while t + p.min_static <= len(seg):                             
                anchor = np.median(seg[t:t + p.min_static])
                if np.all(np.abs(seg[t:t + p.min_static] - anchor) <= p.static_band):
                    e = t + p.min_static
                    while e < len(seg) and abs(seg[e] - anchor) <= p.static_band:
                        e += 1
                    phases.append((a + t, a + e))
                    t = e
                else:
                    t += 1
            merged = []
            for q0, q1 in phases:
                if merged and q0 - merged[-1][1] < p.merge_gap:
                    merged[-1] = (merged[-1][0], q1)
                else:
                    merged.append((q0, q1))
            values = []
            for q0, q1 in merged:
                val = np.median(off[q0:q1])
                m = np.nan_to_num(np.array(motion_dist[q0 + h:q1 - h], dtype=np.float32), nan=1e4)
                if use_motion and len(m) >= 2 * p.min_static:                
                    diff = np.quantile(m, p.motion_q, axis=0) - (shape + val)
                    near = np.abs(diff) <= 40
                    if near.sum() >= 20 and np.median(diff[near]) < -p.motion_tol:
                        val += np.median(diff[near])
                final[q0:q1] = val
                values.append((q0, q1, val))
            bounds = [a] + [x for q0, q1, _ in values for x in (q0, q1)] + [b]
            for k in range(0, len(bounds), 2):                            
                s0, s1 = bounds[k], bounds[k + 1]
                prev = values[k // 2 - 1] if k > 0 else None
                nxt = values[k // 2] if k // 2 < len(values) else None
                line = self.fit_line(off, s0, s1)
                if line is None:
                    continue
                w0, w1 = (prev[0] if prev else s0), (nxt[1] if nxt else s1)
                tt = np.arange(w0, w1)
                x = line(tt)
                if prev:
                    x = np.where((x - prev[2]) * (line(s1 - 1) - prev[2]) <= 0, final[w0:w1], x)
                if nxt:
                    x = np.where((x - nxt[2]) * (line(s0) - nxt[2]) <= 0, nxt[2], x)
                final[w0:w1] = x
        return final

    def run(self, video_path, out_dir):
        '''
        This function tracks both walls, post-processes them and computes the final edge per frame and row.
        Writes the outputs and returns the path of the wall edge csv.
        '''
        S = self.track(video_path)
        final = {}
        for s in SIDES:
            if S[s]["shape"] is None:
                final[s] = np.full(len(S[s]["offsets"]), np.nan)
            else:
                use_motion = self.p.motion_correction and self.p.edge_mode[s] == "gradient"
                final[s] = self.fix_static(S[s]["offsets"], S[s]["motion"], S[s]["shape"], use_motion)

        n = len(final["left"])
        edges = {s: np.full((n, len(self.ys)), np.nan, np.float32) for s in SIDES}
        rows = []
        for s in SIDES:
            for f in np.flatnonzero(~np.isnan(final[s])):
                x = self.to_x(S[s]["shape"] + final[s][f], s)
                edges[s][f] = x
                ok = ~np.isnan(x)
                for y, xv in zip(self.ys[ok][::self.p.csv_y_step], x[ok][::self.p.csv_y_step]):
                    rows.append((f, s, y, round(float(xv), 1)))
        outputs = self.cfg.outputs
        csv_path = None
        if outputs.wall_edge_csv:
            df = pd.DataFrame(rows, columns=["frame", "side", "y", "x"]).sort_values(["frame", "side", "y"], kind="stable")
            csv_path = io.write_csv(df, os.path.join(out_dir, "wall_edge_coordinates.csv"))
        if outputs.wall_profiles_npz:
            np.savez_compressed(os.path.join(out_dir, "wall_profiles.npz"), left=edges["left"], right=edges["right"], y=self.ys)
        if outputs.wall_video:
            info = io.video_info(video_path)
            writer = io.video_writer(os.path.join(out_dir, "wall_overlay_video.mp4"), info["fps"], info["width"], info["height"])
            color = tuple(self.cfg.colors.wall_line)
            for f, frame in io.iter_frames(video_path):
                if f >= n:
                    break
                for s in SIDES:
                    ok = ~np.isnan(edges[s][f])
                    if ok.any():
                        pts = np.column_stack([edges[s][f][ok], self.ys[ok]]).round().astype(np.int32)
                        cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2)
                writer.write(frame)
            writer.release()
        print(f"  wall backend: {self.backend}")
        return csv_path