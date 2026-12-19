"""
ablation.py — systematic ablation of the four design choices, scored by the
CONTROLLABILITY AUC of the RTG sensitivity/specificity frontier.

Metric. RTG conditioning yields a family of operating points; sweeping RTG traces
a curve in ROC space (x = 1 - specificity, y = sensitivity). We report the area
under that swept frontier (trapezoid, anchored at (0,0) and (1,1)). This is the
right target for THIS project: it scores the quality of the *controllable*
frontier, not one fixed operating point.

Cheap vs expensive ablations:
  * loss (focal/ce), feature mask (spectral+EDR), agent subset  -> NO re-prep
    (mask columns / reslice the existing processed_train_dataset.npz).
  * 55s random-sampling augmentation -> requires re-running data_prep with a fixed
    (deterministic) crop, saved as data/processed_train_dataset_fixedcrop.npz;
    point AblationConfig.train_npz at it. (Only this one costs an ECG re-run: set
    the offset in process_single_patient to the is_train=False branch for all
    patients, then run the rest of data_prep unchanged.)

Run:  python ablation.py
"""
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from model import DecisionTransformer
from train import FocalLoss, set_seed
from test import run_rollout
from dataset import DecisionTransformerDataset

FEATURE_COLS = np.load("data/feature_columns.npy", allow_pickle=True).tolist()
SPECTRAL_EDR = ["apnea_band_ratio", "edr_variance"]
AGENT_ORDER  = ["Perfect", "Cautious", "Careless"]   # block order written by data_prep
_TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz   # np.trapz removed in numpy>=2.3


@dataclass
class AblationConfig:
    name: str
    loss: str = "focal"                 # "focal" | "ce"
    use_spectral_edr: bool = True       # False -> drop apnea_band_ratio + edr_variance
    random_sampling_aug: bool = True    # False -> point train_npz at the fixed-crop set
    agents: tuple = ("Perfect", "Cautious", "Careless")
    fm: bool = False                    # True -> ECGFounder chunk-embedding states
                                        # (Tier 0: mean-pool 6 chunks -> 1024-dim state)
    fm_hybrid: bool = False             # True -> handcrafted features (from train/test_npz)
                                        # concat pooled FM embedding -> (44+1024)-dim state
    train_npz: str = "data/processed_train_dataset.npz"
    test_npz:  str = "data/processed_test_dataset.npz"


# One-factor-at-a-time ablations against the full baseline.
ABLATIONS = [
    AblationConfig("baseline"),
    AblationConfig("ce_loss",         loss="ce"),
    AblationConfig("no_spectral_edr", use_spectral_edr=False),
    AblationConfig("no_random_aug",   random_sampling_aug=False,
                   train_npz="data/processed_train_dataset_fixedcrop.npz"),
    AblationConfig("perfect_only",    agents=("Perfect",)),   # drop Careless + Cautious
    # Both winning factors together (fixed crop + expert-only), keeping focal loss
    # and the spectral/EDR features that the one-factor runs showed help.
    AblationConfig("combined_best",   random_sampling_aug=False,
                   train_npz="data/processed_train_dataset_fixedcrop.npz",
                   agents=("Perfect",)),
    # Frozen ECGFounder embeddings in place of the 44 handcrafted features
    # (Tier 0: chunks mean-pooled offline, DT architecture unchanged).
    AblationConfig("fm_tier0",        fm=True,
                   train_npz="data/processed_train_dataset_fm.npz",
                   test_npz="data/processed_test_dataset_fm.npz"),
    # Handcrafted features + pooled ECGFounder embedding, concatenated. Tests whether
    # the FM carries information COMPLEMENTARY to the engineered HRV/EDR features.
    AblationConfig("fm_hybrid",       fm_hybrid=True),
]


def _col_mask(use_spectral_edr):
    """Boolean mask over the feature columns (True = keep)."""
    keep = np.ones(len(FEATURE_COLS), dtype=bool)
    if not use_spectral_edr:
        for c in SPECTRAL_EDR:
            keep[FEATURE_COLS.index(c)] = False
    return keep


def _select_agents(d, agents):
    """Slice the 3x-augmented arrays down to the requested agent blocks."""
    n_blocks = len(AGENT_ORDER)
    n = d["states"].shape[0] // n_blocks                      # rows per agent block
    ep = d["episode_lengths"]; ep_per = len(ep) // n_blocks   # episodes per block
    idx = [AGENT_ORDER.index(a) for a in agents]
    rows = np.concatenate([np.arange(i * n, (i + 1) * n) for i in idx])
    eps  = np.concatenate([ep[i * ep_per:(i + 1) * ep_per] for i in idx])
    return rows, eps


class ArrayDTDataset(Dataset):
    """In-memory DT dataset (mirrors dataset.py's patient-safe windowing)."""
    def __init__(self, states, actions, rtgs, timesteps, context_len=60):
        self.context_len = context_len
        self.states = torch.tensor(np.nan_to_num(states), dtype=torch.float32)
        self.actions = torch.tensor(actions, dtype=torch.long)
        self.rtgs = torch.tensor(np.nan_to_num(rtgs), dtype=torch.float32).unsqueeze(-1)
        self.timesteps = torch.tensor(timesteps, dtype=torch.long)
        t = self.timesteps                                   # keep a window only if timesteps
        self.valid = [i for i in range(len(states) - context_len)   # increase by 1 throughout
                      if torch.all(t[i + 1:i + context_len] == t[i:i + context_len - 1] + 1)]

    def __len__(self):
        return len(self.valid)

    def __getitem__(self, idx):
        i = self.valid[idx]; s = slice(i, i + self.context_len)
        return self.states[s], self.actions[s], self.rtgs[s], self.timesteps[s]


def build_train_dataset(cfg, context_len=60):
    d = np.load(cfg.train_npz)
    rows, _ = _select_agents(d, cfg.agents)
    if cfg.fm:
        states = d["states"][rows].mean(axis=1)                      # (M, 6, fm_dim) -> (M, fm_dim)
    elif cfg.fm_hybrid:
        # Same (patient, minute, agent) row order in both npz files by construction
        # (prep_fm_data mirrors data_prep's segmentation and agent blocks exactly).
        fm = np.load("data/processed_train_dataset_fm.npz")["states"][rows].mean(axis=1)
        hand = d["states"][rows][:, _col_mask(cfg.use_spectral_edr)]
        states = np.concatenate([hand, fm], axis=1)                  # (M, D' + fm_dim)
    else:
        states = d["states"][rows][:, _col_mask(cfg.use_spectral_edr)]   # (M, D')
    return ArrayDTDataset(states, d["actions"][rows], d["rtgs"][rows],
                          d["timesteps"][rows], context_len)


def train_variant(cfg, epochs=10, device=None, seed=42):
    set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ds = build_train_dataset(cfg)
    dl = DataLoader(ds, batch_size=16, shuffle=True, num_workers=0, pin_memory=True)
    state_dim = ds.states.shape[1]

    model = DecisionTransformer(state_dim=state_dim, max_ep_len=2000).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    total = epochs * len(dl); warm = int(0.1 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(1, warm) if s < warm
        else max(0.0, (total - s) / max(1, total - warm)))

    lab = ds.actions.numpy()
    w = torch.tensor([np.sqrt(len(lab) / (lab == 0).sum()),
                      np.sqrt(len(lab) / (lab == 1).sum())],
                     dtype=torch.float32, device=device)
    # Both losses share the sqrt class weights, so the ablation isolates ONLY the
    # focal (1-pt)^gamma modulating term.
    criterion = FocalLoss(alpha=w, gamma=2.0) if cfg.loss == "focal" \
        else nn.CrossEntropyLoss(weight=w)

    model.train()
    for _ in range(epochs):
        for s, a, r, t in dl:
            s, a, r, t = s.to(device), a.to(device), r.to(device), t.to(device)
            opt.zero_grad()
            logits = model(s, a, r, t).reshape(-1, 2)       # (B*seq, 2)
            loss = criterion(logits, a.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    return model, state_dim


def controllability_auc(points):
    """points: list of (sensitivity, specificity). AUC of the swept frontier."""
    pts = sorted((1 - spec, sens) for sens, spec in points)   # (FPR, TPR), sorted by FPR
    xs = [0.0] + [x for x, _ in pts] + [1.0]
    ys = [0.0] + [y for _, y in pts] + [1.0]
    return float(_TRAPZ(ys, xs))


def evaluate_variant(model, cfg, rtg_targets=(5000, 3000, 1000, 0, -1000, -3000), device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    test = DecisionTransformerDataset(cfg.test_npz, context_len=60)
    if cfg.fm:
        test.states = test.states.mean(dim=1)                       # Tier-0 pool, match training
    elif cfg.fm_hybrid:
        fm = np.load("data/processed_test_dataset_fm.npz")["states"]
        fm = torch.tensor(np.nan_to_num(fm), dtype=torch.float32).mean(dim=1)
        hand = test.states[:, _col_mask(cfg.use_spectral_edr)]
        test.states = torch.cat([hand, fm], dim=1)                  # match training features
    else:
        test.states = test.states[:, _col_mask(cfg.use_spectral_edr)]   # match training features
    rtg_scale = float(np.load("data/rtg_scale_fm.npy" if cfg.fm else "data/rtg_scale.npy")[0])
    pts = [run_rollout(model, test, float(r), rtg_scale, device, 60) for r in rtg_targets]
    return controllability_auc(pts), pts


def run_ablations(configs=ABLATIONS, epochs=10):
    rows = []
    for cfg in configs:
        print(f"\n===== Ablation: {cfg.name} =====")
        model, dim = train_variant(cfg, epochs=epochs)
        auc, pts = evaluate_variant(model, cfg)
        print(f"[{cfg.name}] state_dim={dim}  controllability AUC={auc:.4f}")
        rows.append((cfg.name, dim, auc, pts))
    print("\n name                dim   AUC")
    for name, dim, auc, _ in rows:
        print(f" {name:18s} {dim:4d}  {auc:.4f}")
    return rows


def _summarize(aucs, seeds):
    """Per-config mean/std and the PAIRED per-seed delta vs baseline. Pairing on the
    SAME seed cancels the shared seed variance, so it is the sensitive test of whether
    a component truly moves the frontier (the marginal means are noise-dominated).
    aucs maps config -> {seed: auc}, so deltas are computed only on shared seeds."""
    base = aucs.get("baseline", {})
    print(f"\n===== MULTI-SEED SUMMARY ({len(seeds)} seeds requested) =====")
    print(f"{'config':16s} {'mean':>7s} {'std':>6s}   paired delta vs baseline (effect of REMOVING it)")
    for name, per_seed in aucs.items():
        vals = np.array([per_seed[s] for s in sorted(per_seed)])
        if len(vals) == 0:
            continue
        line = f"{name:16s} {vals.mean():7.4f} {vals.std():6.4f}"
        if name != "baseline":
            common = sorted(set(per_seed) & set(base))     # seeds where BOTH configs ran
            if common:
                d = np.array([per_seed[s] - base[s] for s in common])
                n_up = int((d > 0).sum())
                line += f"   {d.mean():+.4f} +/- {d.std():.4f}  ({n_up}/{len(d)} seeds: removing raised AUC)"
        print(line, flush=True)


def run_multiseed(configs, epochs, seeds, resume=True):
    """Train+eval every config on each seed, appending to ablation_seeds.csv. RESUMABLE:
    any (seed,config) already in the CSV is skipped, so a relaunch continues where an
    interrupt left off and future kills never lose completed work."""
    import csv, gc, os as _os
    path = "ablation_seeds.csv"
    aucs = {c.name: {} for c in configs}                   # config -> {seed: auc}
    done = set()
    if resume and _os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                done.add((int(row["seed"]), row["config"]))
                if row["config"] in aucs:
                    aucs[row["config"]][int(row["seed"])] = float(row["auc"])
        print(f"Resuming: {len(done)} (seed,config) runs already complete; skipping those.", flush=True)
    new_file = not (resume and _os.path.exists(path))
    with open(path, "a", newline="") as f:
        wr = csv.writer(f)
        if new_file:
            wr.writerow(["seed", "config", "state_dim", "auc"]); f.flush()
        for s in seeds:
            print(f"\n########## SEED {s} ##########", flush=True)
            for cfg in configs:
                if (s, cfg.name) in done:
                    print(f"[seed {s}] {cfg.name:16s} SKIP (cached AUC={aucs[cfg.name][s]:.4f})", flush=True)
                    continue
                model, dim = train_variant(cfg, epochs=epochs, seed=s)
                auc, _ = evaluate_variant(model, cfg)
                aucs[cfg.name][s] = auc
                wr.writerow([s, cfg.name, dim, f"{auc:.6f}"]); f.flush()
                print(f"[seed {s}] {cfg.name:16s} AUC={auc:.4f}", flush=True)
                del model; gc.collect()                    # 6GB card: free between builds
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    _summarize(aucs, seeds)
    return aucs


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Run DT ablation study (controllability AUC).")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--skip", nargs="*", default=[], help="ablation names to skip, e.g. no_random_aug")
    ap.add_argument("--only", nargs="*", default=None, help="run only these ablation names")
    ap.add_argument("--seeds", nargs="*", type=int, default=None,
                    help="repeat each config across these seeds; report mean±std + paired deltas")
    args = ap.parse_args()
    cfgs = [c for c in ABLATIONS if (args.only is None or c.name in args.only)]
    cfgs = [c for c in cfgs if c.name not in args.skip]
    if args.seeds:
        run_multiseed(cfgs, args.epochs, args.seeds)
    else:
        run_ablations(cfgs, epochs=args.epochs)
