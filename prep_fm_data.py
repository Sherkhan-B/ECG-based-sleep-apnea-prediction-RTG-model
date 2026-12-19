"""
prep_fm_data.py — precompute ECG foundation-model chunk embeddings as Decision
Transformer states, in place of the 44 handcrafted features.

Mirrors data_prep's minute segmentation EXACTLY — same 60s windows, 55s crop,
train random / test fixed offset, per-patient timesteps, apnea labels, the
Perfect/Cautious/Careless agents, and the RTG normalization — but each minute's
state is now 6x 10s ECG-FM chunk embeddings instead of HRV/morphology/spectral
features. RobustScaler is intentionally DROPPED: FM embeddings are already
learned, bounded representations (ChunkAggregator's LayerNorm handles scale).

Output (non-destructive — separate from the handcrafted set):
    data/processed_train_dataset_fm.npz
    data/processed_test_dataset_fm.npz
    data/rtg_scale_fm.npy

State tensor per split:
    --pool none  -> (N, 6, fm_dim)   Tier 1 (learned aggregator in the DT)   [default]
    --pool mean  -> (N, fm_dim)      Tier 0 (DT unchanged, state_dim = fm_dim)

Usage (run from the project root):
    python prep_fm_data.py --ckpt checkpoint/1_lead_ECGFounder.pth --device cuda
    python prep_fm_data.py --limit 1 --fm-dim 32          # fallback-CNN dry run (no ckpt)

Cost: the FM forward runs over ~34k minutes x 6 chunks. This — not DT training —
is the slow step; use --device cuda. (Patients run sequentially because the torch
encoder is not fork-safe; batching minutes would speed a CPU run.)
"""
import os
import sys
import argparse
import hashlib
import numpy as np
import torch
import wfdb
import neurokit2 as nk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chunking import encode_minute
from ecg_fm_encoder import ECGFMEncoder, load_ecg_fm
from data_prep import calculate_rtg_and_rewards          # identical reward/RTG semantics
from sklearn.linear_model import LogisticRegression

DB = "apnea-ecg-database-1.0.0"


def extract_patient(pid, encoder, is_train, enc_kw):
    """One patient -> (list of per-minute states, actions). Mirrors the minute loop
    of data_prep.process_single_patient, but each state is FM chunk embeddings of
    the raw 55s window rather than handcrafted features."""
    seed = int(hashlib.md5(pid.encode()).hexdigest(), 16) % (2 ** 32)
    rng = np.random.default_rng(seed)                     # SAME per-patient seed policy

    rec = wfdb.rdrecord(os.path.join(DB, pid))
    ann = wfdb.rdann(os.path.join(DB, pid), "apn")
    ecg, fs, labels = rec.p_signal[:, 0], rec.fs, ann.symbol
    cleaned = nk.ecg_clean(ecg, sampling_rate=fs)         # same Layer-0 cleaning as data_prep

    states, actions, emb_shape = [], [], None
    for i in range(len(labels)):
        actions.append(1 if labels[i] == "A" else 0)
        offset = rng.integers(0, int(5 * fs)) if is_train else int(2.5 * fs)   # SAME crop policy
        s = int(i * 60 * fs) + offset
        e = s + int(55 * fs)
        chunk = cleaned[s:e]                              # (<=55*fs,)
        if len(chunk) >= int(10 * fs):                   # need at least one full 10s chunk
            emb = encode_minute(chunk, fs, encoder, **enc_kw).astype(np.float32)
            emb_shape = emb.shape                         # (6, fm_dim) or (fm_dim,)
            states.append(emb)
        else:
            states.append(None)                          # short tail minute -> zero-filled below

    if emb_shape is None:
        return [], np.array([])
    zero = np.zeros(emb_shape, dtype=np.float32)          # keep len(states)==len(labels)
    states = [st if st is not None else zero for st in states]
    return states, np.array(actions)


def build(patients, encoder, is_train, enc_kw):
    """Aggregate all patients -> (states (N,...), actions, timesteps, episode_lengths)."""
    all_s, all_a, all_t, ep = [], [], [], []
    for pid in patients:
        print(f"--- {pid} ---", flush=True)
        try:
            st, ac = extract_patient(pid, encoder, is_train, enc_kw)
        except Exception as ex:
            print(f"  {pid}: FAILED ({type(ex).__name__}: {ex}); skipped")
            continue
        if len(st) == 0:
            print(f"  {pid}: no usable minutes; skipped")
            continue
        all_s.extend(st)
        all_a.extend(ac.tolist())
        all_t.extend(range(len(ac)))                     # per-patient timesteps reset to 0
        ep.append(len(ac))
    return np.stack(all_s), np.array(all_a), np.array(all_t), ep


def augment(states, labels, timesteps, ep):
    """Perfect/Cautious/Careless agents — identical thresholds to data_prep. The LR
    baseline is fit on a 2-D (chunk-mean-pooled) view of the FM states."""
    states_2d = states.mean(axis=1) if states.ndim == 3 else states     # (N, fm_dim)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(states_2d, labels)
    p = clf.predict_proba(states_2d)[:, 1]
    agents = {"Perfect":  labels.copy(),
              "Cautious": (p >= 0.20).astype(int),
              "Careless": (p >= 0.80).astype(int)}
    aug_s, aug_a, aug_r, aug_t = [], [], [], []
    for name, acts in agents.items():
        rtg = calculate_rtg_and_rewards(acts, labels, ep)               # shared reward logic
        aug_s.append(states); aug_a.append(acts); aug_r.append(rtg); aug_t.append(timesteps)
        sens = acts[labels == 1].mean() if (labels == 1).any() else float("nan")
        print(f"  {name:8s} mean RTG {rtg.mean():.1f} | sens {sens:.2f}")
    return (np.concatenate(aug_s, axis=0), np.concatenate(aug_a),      # states (3N, ...)
            np.concatenate(aug_r), np.concatenate(aug_t))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Precompute ECG-FM chunk embeddings for the DT.")
    ap.add_argument("--ckpt", default=None, help="ECG-FM checkpoint; omit -> fallback CNN (dry run)")
    ap.add_argument("--pool", choices=["none", "mean"], default="none")
    ap.add_argument("--fm-dim", type=int, default=1024)   # ECGFounder deep-feature dim
    ap.add_argument("--fm-fs", type=int, default=500, help="FM input rate (DB is 100Hz -> resampled)")
    ap.add_argument("--in-leads", type=int, default=1, help="12 for a 12-lead FM (single lead broadcast)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0, help="first N patients/split (0=all; for dry runs)")
    args = ap.parse_args()

    os.makedirs("data", exist_ok=True)
    if args.ckpt:
        encoder = load_ecg_fm(args.ckpt, fm_dim=args.fm_dim, in_leads=args.in_leads, freeze=True)
    else:
        print("WARNING: no --ckpt given; using fallback CNN encoder (wiring/dry-run only).")
        encoder = ECGFMEncoder(fm_dim=args.fm_dim, in_leads=args.in_leads, freeze=True)
    encoder = encoder.to(args.device).eval()
    enc_kw = dict(fm_fs=args.fm_fs, in_leads=args.in_leads, pool=args.pool, device=args.device)

    # ── TRAIN ────────────────────────────────────────────────────────────────
    train = ([f"a{i:02d}" for i in range(1, 21)] +
             [f"c{i:02d}" for i in range(1, 11)] +
             [f"b{i:02d}" for i in range(1, 6)])
    if args.limit:
        train = train[:args.limit]
    st, ac, ts, ep = build(train, encoder, is_train=True, enc_kw=enc_kw)
    aug_s, aug_a, aug_r, aug_t = augment(st, ac, ts, ep)
    rtg_scale = 10.0 * max(ep)                             # SAME formula as data_prep
    aug_r = aug_r / rtg_scale
    np.save("data/rtg_scale_fm.npy", np.array([rtg_scale]))
    np.savez("data/processed_train_dataset_fm.npz",
             states=aug_s, actions=aug_a, rtgs=aug_r, timesteps=aug_t,
             episode_lengths=np.array(ep * 3))
    print(f"TRAIN saved -> states={aug_s.shape}  rtg_scale={rtg_scale:.1f}")

    # ── TEST ─────────────────────────────────────────────────────────────────
    test = [f"x{i:02d}" for i in range(1, 36)]
    if args.limit:
        test = test[:args.limit]
    st, ac, ts, ep = build(test, encoder, is_train=False, enc_kw=enc_kw)
    rtgs = np.full(len(ac), 0.5, dtype=float)              # placeholder (overwritten by RTG sweep)
    np.savez("data/processed_test_dataset_fm.npz",
             states=st, actions=ac, rtgs=rtgs, timesteps=ts,
             episode_lengths=np.array(ep))
    print(f"TEST saved  -> states={st.shape}")
