"""
prep_noaug_train.py — build the fixed-crop (NO 55s random-sampling augmentation)
training set for the 'no_random_aug' ablation in ablation.py.

Uses the deterministic 2.5s center crop (is_train=False) instead of the random
0-5s offset. Saves to a SEPARATE npz so the main train set is untouched, and
reuses the existing scaler + rtg_scale so the ONLY difference vs. baseline is the
crop jitter -- a clean isolation of the augmentation's effect.

Feature extraction is SEQUENTIAL (no ProcessPoolExecutor). data_prep's parallel
path re-imports the launching script in each spawned worker, which throws a
BrokenProcessPool when this is started from another process (e.g. overnight.py)
on Windows 'spawn'. Sequential is slower (~1h for 35 patients) but robust.

Run AFTER data_prep.py.
"""
import numpy as np
import pandas as pd
import joblib
from data_prep import process_single_patient, generate_synthetic_agents


def extract_sequential(patients, is_train=False):
    """Mirror data_prep.download_and_extract_features but call process_single_patient
    in a plain loop -- no multiprocessing."""
    all_states, all_actions, all_ts, ep = [], [], [], []
    for pid in patients:
        states, actions, _ = process_single_patient((pid, is_train))   # is_train=False -> fixed crop
        if len(states) > 0:
            all_states.extend(states)
            all_actions.extend(list(actions))
            all_ts.extend(range(len(actions)))                         # per-patient timesteps reset
            ep.append(len(actions))
    master_cols = np.load('data/feature_columns.npy', allow_pickle=True).tolist()
    df = pd.DataFrame(all_states).fillna(0.0).reindex(columns=master_cols, fill_value=0.0)
    return df.to_numpy(), np.array(all_actions), np.array(all_ts), ep


if __name__ == "__main__":
    train = ([f'a{i:02d}' for i in range(1, 21)] +
             [f'c{i:02d}' for i in range(1, 11)] +
             [f'b{i:02d}' for i in range(1, 6)])

    # is_train=False -> deterministic 2.5s crop (NO augmentation); reuses locked columns.
    raw_states, labels, timesteps, ep = extract_sequential(train, is_train=False)

    scaler = joblib.load('data/robust_scaler.pkl')           # same scaler as baseline
    scaled = scaler.transform(raw_states)

    aug_s, aug_a, aug_r, aug_t = generate_synthetic_agents(scaled, labels, timesteps, ep)

    rtg_scale = float(np.load('data/rtg_scale.npy')[0])      # same RTG scale as baseline
    aug_r = aug_r / rtg_scale

    out = 'data/processed_train_dataset_fixedcrop.npz'
    np.savez(out, states=aug_s, actions=aug_a, rtgs=aug_r, timesteps=aug_t,
             episode_lengths=np.array(ep * 3))
    print(f"Saved {out}  states={aug_s.shape}")
