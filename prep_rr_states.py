"""
prep_rr_states.py — DT datasets whose state adds the multi-minute ECG encoder's logit.

State per minute = [44 handcrafted features of the final (fixed-crop) pipeline,
standardised cross-fitted RR/R-amplitude CNN logit from rr_encoder.py] -> 45 dims.
Everything else matches the final model's data: the same reward, the same three
demonstrators (Perfect / LR >= 0.2 / LR >= 0.8, the logistic regression now fitted on
the 45-dim training states), and the same RTG scale (data/rtg_scale.npy).

Rows keep the order of the existing files (fixed-crop train: a01..a20, c01..c10,
b01..b05; test: data/processed_test_dataset.npz), and a `record` array is added so
per-recording analyses can name recordings. Episodes are matched to recordings by
(length, per-minute label sequence), which is unique for all 70 recordings.

Output: data/processed_train_dataset_rr.npz, data/processed_test_dataset_rr.npz

Run AFTER rr_encoder.py:  .venv/Scripts/ablation_python.exe -u prep_rr_states.py
"""
import numpy as np

from data_prep import generate_synthetic_agents
from rr_features import TRAIN, TEST


def records_of(labels, timesteps, candidates, labels_by_rec):
    """Recording id of every row, matching each episode (timesteps reset to 0) by length + labels."""
    starts = np.where(timesteps == 0)[0]
    ends = np.r_[starts[1:], len(timesteps)]
    rec = np.empty(len(timesteps), dtype=object)
    for s, e in zip(starts, ends):
        m = [r for r in candidates
             if len(labels_by_rec[r]) == e - s and np.array_equal(labels_by_rec[r], labels[s:e])]
        if len(m) != 1:
            raise ValueError(f"episode starting at row {s} matches {m}")
        rec[s:e] = m[0]
    return rec.astype(str)


if __name__ == "__main__":
    ser = np.load("data/rr_series.npz")
    lg = np.load("data/rr_cnn_logits.npz")
    labels_by_rec = {r: ser[f"{r}_labels"].astype(int) for r in TRAIN + TEST}
    logits = {r: lg[r] for r in TRAIN + TEST}
    print(f"encoder: {lg['mode']} {int(lg['window_min'])}-min window, {int(lg['epochs'])} epochs", flush=True)

    tr = np.load("data/processed_train_dataset_fixedcrop.npz")
    n = len(tr["actions"]) // 3                                       # Perfect block = labels
    hand_tr, y_tr, ts_tr = tr["states"][:n], tr["actions"][:n].astype(int), tr["timesteps"][:n]
    rec_tr = records_of(y_tr, ts_tr, TRAIN, labels_by_rec)
    te = np.load("data/processed_test_dataset.npz")
    hand_te, y_te, ts_te = te["states"], te["actions"].astype(int), te["timesteps"]
    rec_te = records_of(y_te, ts_te, TEST, labels_by_rec)

    # timesteps are the minute index within the recording, i.e. the label / logit index
    z_tr = np.array([logits[r][t] for r, t in zip(rec_tr, ts_tr)], dtype=np.float32)
    z_te = np.array([logits[r][t] for r, t in zip(rec_te, ts_te)], dtype=np.float32)
    mu, sd = z_tr.mean(), z_tr.std()                                  # out-of-fold training statistics
    S_tr = np.concatenate([hand_tr, ((z_tr - mu) / sd)[:, None]], axis=1)
    S_te = np.concatenate([hand_te, ((z_te - mu) / sd)[:, None]], axis=1)

    ep = list(tr["episode_lengths"][: len(tr["episode_lengths"]) // 3])
    aug_s, aug_a, aug_r, aug_t = generate_synthetic_agents(S_tr, y_tr, ts_tr, ep)
    rtg_scale = float(np.load("data/rtg_scale.npy")[0])              # same scale as the final model
    np.savez("data/processed_train_dataset_rr.npz", states=aug_s, actions=aug_a, rtgs=aug_r / rtg_scale,
             timesteps=aug_t, episode_lengths=np.array(ep * 3), record=np.tile(rec_tr, 3))
    np.savez("data/processed_test_dataset_rr.npz", states=S_te, actions=y_te, rtgs=te["rtgs"],
             timesteps=ts_te, episode_lengths=te["episode_lengths"], record=rec_te)
    print(f"saved train states {aug_s.shape}, test states {S_te.shape} (rtg_scale {rtg_scale:.0f})", flush=True)
