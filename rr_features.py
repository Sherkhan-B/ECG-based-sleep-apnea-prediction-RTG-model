"""
rr_features.py — beat-to-beat series for the multi-minute ECG encoder (rr_encoder.py).

The apnea signature is a modulation of heart rate and respiration over tens of
seconds to minutes, which per-minute features only partly capture. This script
turns every recording into two continuous series sampled at 4 Hz:

  RR  — RR interval (s), from NeuroKit2 R-peaks on the same cleaned ECG as data_prep
  AMP — R-peak amplitude (|ECG| at the peak, polarity-agnostic): ECG-derived respiration

Beats outside 0.3–2.0 s or > 30 % away from the local median RR are dropped before
resampling (standard RR cleaning); amplitude outliers (> 3x from the local median)
likewise. Per-minute labels come from the .apn annotations (one per minute, from
sample 0). No label is used to build the series. NeuroKit2 peaks agree with the
database's machine QRS annotations (99%+ of beats within 50 ms) and need less
cleaning (1.7 % vs 2.4 % of RR dropped on average); c04 and x29 lose ~30 % with
either detector (irregular rhythm), and interpolation bridges the dropped beats.

Output: data/rr_series.npz  with  <rec>_rr, <rec>_amp (4 Hz), <rec>_labels  for all
70 recordings (a01–a20, b01–b05, c01–c10 released; x01–x35 withheld).

Run:  .venv/Scripts/ablation_python.exe -u rr_features.py
"""
import os
import numpy as np
import wfdb
import neurokit2 as nk
from scipy.ndimage import median_filter

DB = "apnea-ecg-database-1.0.0"
FS_OUT = 4.0                                              # Hz, uniform resampling grid
TRAIN = ([f"a{i:02d}" for i in range(1, 21)] + [f"c{i:02d}" for i in range(1, 11)] +
         [f"b{i:02d}" for i in range(1, 6)])             # same order as prep_noaug_train.py
TEST = [f"x{i:02d}" for i in range(1, 36)]


def beat_series(record):
    """One recording -> (rr_4hz, amp_4hz, labels, cleaning stats)."""
    rec = wfdb.rdrecord(os.path.join(DB, record))
    ann = wfdb.rdann(os.path.join(DB, record), "apn")
    fs = rec.fs
    if not np.array_equal(ann.sample, np.arange(len(ann.sample)) * 60 * fs):
        raise ValueError(f"{record}: .apn annotations are not on the 1-minute grid")
    labels = np.array([1 if s == "A" else 0 for s in ann.symbol], dtype=np.int8)

    ecg = nk.ecg_clean(rec.p_signal[:, 0], sampling_rate=fs)        # Layer-0 cleaning, as data_prep
    _, info = nk.ecg_peaks(ecg, sampling_rate=fs)
    r = np.asarray(info["ECG_R_Peaks"], dtype=int)

    # Amplitude = largest |ECG| within ±50 ms of each peak (polarity-agnostic). Beat TIMES stay
    # at NeuroKit2's peaks: moving them to the |ECG| maximum jumps between R and S on some leads.
    w = int(0.05 * fs)
    win = np.clip(r[:, None] + np.arange(-w, w + 1)[None, :], 0, len(ecg) - 1)
    amp = np.abs(ecg[win]).max(1)

    # RR interval i spans beats i -> i+1 and is stamped at beat i+1
    rr, t_rr = np.diff(r) / fs, r[1:] / fs
    ok_rr = (rr >= 0.3) & (rr <= 2.0)
    ok_rr &= np.abs(rr / median_filter(rr, size=5, mode="nearest") - 1) <= 0.3
    amp_med = median_filter(amp, size=15, mode="nearest")
    ok_amp = (amp >= amp_med / 3) & (amp <= amp_med * 3)

    grid = np.arange(int(np.ceil(len(ecg) / fs * FS_OUT))) / FS_OUT
    rr_u = np.interp(grid, t_rr[ok_rr], rr[ok_rr]).astype(np.float32)      # holds edge values
    amp_u = np.interp(grid, r[ok_amp] / fs, amp[ok_amp]).astype(np.float32)
    stats = dict(beats=len(r), rr_dropped=1 - ok_rr.mean(), amp_dropped=1 - ok_amp.mean(),
                 minutes=len(labels), signal_min=len(ecg) / fs / 60)
    return rr_u, amp_u, labels, stats


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    out = {}
    for rec in TRAIN + TEST:
        rr_u, amp_u, labels, st = beat_series(rec)
        out[f"{rec}_rr"], out[f"{rec}_amp"], out[f"{rec}_labels"] = rr_u, amp_u, labels
        print(f"{rec}: {st['minutes']} labelled min / {st['signal_min']:.0f} min signal | {st['beats']} beats | "
              f"RR dropped {st['rr_dropped']:.2%} | AMP dropped {st['amp_dropped']:.2%}", flush=True)
    out["fs"] = np.array([FS_OUT])
    np.savez_compressed("data/rr_series.npz", **out)
    n_tr = sum(len(out[f"{r}_labels"]) for r in TRAIN); n_te = sum(len(out[f"{r}_labels"]) for r in TEST)
    print(f"saved data/rr_series.npz | released minutes {n_tr} | withheld minutes {n_te}", flush=True)
