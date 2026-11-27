import numpy as np
import pandas as pd
from scipy.signal import welch

def side_signal(df, side, n_frames):                        # 1D array; distant tip per frame (x min left, x max right)
   d = df[(df.side == side) & (df.frame < n_frames)]
   sig = np.full(n_frames, np.nan)
   if d.empty:
       return sig
   agg = d.groupby("frame")["x_global"].min() if side == "left" else d.groupby("frame")["x_global"].max()
   sig[agg.index.values] = agg.values                       # frames without valid tip => remain empty
   return sig

def interp_nan(sig):
   idx = np.arange(len(sig))
   ok = ~np.isnan(sig)
   if ok.sum() < 15:
       return None
   return np.interp(idx, idx[ok], sig[ok])                  # fills in nan gaps in sig for frequency analysis

def score_side(df, side, n_frames, fps, band=(3, 25), n_expected=(2,10)):           # calculate 4 subscores => main score
   d = df[df.side == side]
   frames_with = d.groupby("frame").size()
   # Detection rate (Frames with at least 1 tip)
   detect = len(frames_with) / max(n_frames, 1)
   # Plausible whisker number (min. 2, max. 10)
   count_ok = ((frames_with >= n_expected[0]) & (frames_with <= n_expected[1])).sum() / max(n_frames, 1)

   sig = side_signal(df, side, n_frames)
   sig_i = interp_nan(sig)
   if sig_i is None or detect < 0.05:
       return dict(detect=detect, smooth=0.0, period=0.0, count=count_ok, total=0.0)

   # Smoothness
   span = np.nanpercentile(sig, 95) - np.nanpercentile(sig, 5) + 1e-6
   raw_diffs = np.abs(np.diff(sig))                         # between most distant tips in consecutive frames
   valid_diffs = raw_diffs[~np.isnan(raw_diffs)]            # filters out all NaNs => only real consecutive pairs remain
   if len(valid_diffs) < 5:
       smooth = 0.0
   else:
       jump = np.median(valid_diffs) / span                 # small movements: jump near 0, smooth near 1
       smooth = float(np.exp(-5.0 * jump))                  # much noise => smooth exponential near 0
   # Periodicity
   high_hz = min(band[1], 0.45 * fps)                       # camera can capture max. 0.5*fps => to be save 0.45*fps
   if high_hz <= band[0]:
       period = 0.0
   else:
       f, p = welch(sig_i - sig_i.mean(), fs=fps, nperseg=min(256, len(sig_i)))     # Welchs power spectral density: divides motion in single oscillation frequencies; f=frequencies, p=power (signal intensity at each frequency) 
       in_band = p[(f >= band[0]) & (f <= high_hz)].sum()                           # sum of signal intensities within whisking Hz span
       period = float(in_band / (p.sum() + 1e-12))                                  # ratio of total motion within typical whisking Hz span; high period = much movement between 5 + 25 Hz

   # total score
   quality = (smooth + period + count_ok) / 3      # average of quality features
   total = float(detect * quality)                                  # detection rate makes sure that parameter set also must have a high detection rate
   
   return dict(detect=detect, smooth=smooth, period=period, count=count_ok, total=total)

def score_run(csv_path_or_df, n_frames, fps):
   df = pd.read_csv(csv_path_or_df) if isinstance(csv_path_or_df, str) else csv_path_or_df
   L = score_side(df, "left", n_frames, fps)
   R = score_side(df, "right", n_frames, fps)
   
   return dict(
       left=L,
       right=R,
       detect=(L["detect"] + R["detect"]) / 2.0,
       smooth=(L["smooth"] + R["smooth"]) / 2.0,
       period=(L["period"] + R["period"]) / 2.0,
       count=(L["count"] + R["count"]) / 2.0,
       total=(L["total"] + R["total"]) / 2.0
   )