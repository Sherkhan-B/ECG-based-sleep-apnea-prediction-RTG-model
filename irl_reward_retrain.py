"""
irl_reward_retrain.py — "impact of the reward function" experiment.

Retrains the final DT config (fixed-crop, all 3 demonstrators, focal loss) with the
reward matrix REPLACED by the IRL-learned near-symmetric matrix, then sweeps the
same normalized RTG fractions as the hand-set sweep and reports the frontier +
controllability AUC. Answers: does the controllable dial depend on the hand-set
FN-averse asymmetry, or does any monotone clinical reward induce it?

Learned matrix (MaxEnt IRL on proxy demonstrations, see paper):
    TP +1.123  TN +1.635  FP -1.635  FN -1.123
Run:  .venv/Scripts/ablation_python.exe -u irl_reward_retrain.py
"""
import csv
import numpy as np
import torch

from ablation import ABLATIONS, ArrayDTDataset, train_variant, controllability_auc
from dataset import DecisionTransformerDataset
from model import DecisionTransformer

W = {"TP": 1.123, "TN": 1.635, "FP": -1.635, "FN": -1.123}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CTX = 60
# same normalized fractions as the hand-set sweep (raw / 4890)
FRACS = [1.0225, 0.6135, 0.2045, 0.0, -0.2045, -0.6135]


def reward(pred, truth):
    if pred == 1 and truth == 1:
        return W["TP"]
    if pred == 0 and truth == 0:
        return W["TN"]
    if pred == 1 and truth == 0:
        return W["FP"]
    return W["FN"]


def rebuild_rtgs(npz_path):
    """Recompute per-step RTGs of the 3-demonstrator training set under the learned
    reward. Labels = the Perfect block's actions (first third of rows)."""
    d = np.load(npz_path)
    acts, ep = d["actions"], list(d["episode_lengths"])
    n = len(acts) // 3
    labels = acts[:n]
    ep_one = ep[: len(ep) // 3]
    rtgs = np.zeros(len(acts), dtype=np.float32)
    for b in range(3):                                     # per demonstrator block
        off = b * n
        idx = 0
        for L in ep_one:
            run = 0.0
            for j in reversed(range(idx, idx + L)):
                run += reward(int(acts[off + j]), int(labels[j]))
                rtgs[off + j] = run
            idx += L
    # float() cast matters: np.int64 episode lengths would make scale float64 and
    # poison downstream torch tensors with Double dtype
    scale = float(max(abs(v) for v in W.values()) * max(ep_one))   # analog of 10 * max_ep
    return d["states"], acts, rtgs / scale, d["timesteps"], ep, scale


def rollout(model, ds, target_frac, scale):
    model.eval()
    ss = tuple(ds.states.shape[1:])
    sh = torch.zeros((1, CTX, *ss), device=DEV)
    ah = torch.zeros((1, CTX), dtype=torch.long, device=DEV)
    rh = torch.zeros((1, CTX, 1), device=DEV)
    th = torch.zeros((1, CTX), dtype=torch.long, device=DEV)
    cur = target_frac * scale
    tp = tn = fp = fn = 0
    with torch.no_grad():
        for t in range(len(ds.states)):
            st = int(ds.timesteps[t])
            if st == 0 and t > 0:
                sh = torch.zeros((1, CTX, *ss), device=DEV)
                ah = torch.zeros((1, CTX), dtype=torch.long, device=DEV)
                rh = torch.zeros((1, CTX, 1), device=DEV)
                th = torch.zeros((1, CTX), dtype=torch.long, device=DEV)
                cur = target_frac * scale
            st = min(st, model.embed_timestep.num_embeddings - 1)
            s = ds.states[t].to(DEV)
            y = int(ds.actions[t])
            nr = float(max(-1.0, min(1.0, cur / scale)))
            sh = torch.cat([sh[:, 1:], s.unsqueeze(0).unsqueeze(0)], dim=1)
            rh = torch.cat([rh[:, 1:], torch.tensor([[[nr]]], device=DEV)], dim=1)
            th = torch.cat([th[:, 1:], torch.tensor([[st]], device=DEV)], dim=1)
            pred = int(torch.argmax(model(sh, ah, rh, th)[0, -1]))
            ah = torch.cat([ah[:, 1:], torch.tensor([[pred]], device=DEV)], dim=1)
            cur -= reward(pred, y)
            if pred == 1 and y == 1:
                tp += 1
            elif pred == 0 and y == 0:
                tn += 1
            elif pred == 1 and y == 0:
                fp += 1
            else:
                fn += 1
    return tp / (tp + fn), tn / (tn + fp)


if __name__ == "__main__":
    import train as train_mod

    cfg = next(c for c in ABLATIONS if c.name == "no_random_aug")
    states, acts, rtgs, ts, ep, scale = rebuild_rtgs(cfg.train_npz)
    print(f"IRL-reward RTGs rebuilt: scale={scale:.1f} range=[{rtgs.min():.3f},{rtgs.max():.3f}]", flush=True)

    results = {}
    for seed in [42, 0, 1]:
        train_mod.set_seed(seed)
        ds = ArrayDTDataset(states, acts, rtgs, ts, CTX)
        from torch.utils.data import DataLoader
        dl = DataLoader(ds, batch_size=16, shuffle=True, num_workers=0, pin_memory=True)
        model = DecisionTransformer(state_dim=ds.states.shape[1], max_ep_len=2000).to(DEV)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        total = 10 * len(dl)
        warm = int(0.1 * total)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: s / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
        lab = ds.actions.numpy()
        wts = torch.tensor([np.sqrt(len(lab) / (lab == 0).sum()), np.sqrt(len(lab) / (lab == 1).sum())],
                           dtype=torch.float32, device=DEV)
        crit = train_mod.FocalLoss(alpha=wts, gamma=2.0)
        model.train()
        for _ in range(10):
            for s, a, r, t in dl:
                s, a, r, t = s.to(DEV), a.to(DEV), r.to(DEV), t.to(DEV)
                opt.zero_grad()
                loss = crit(model(s, a, r, t).reshape(-1, 2), a.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

        test = DecisionTransformerDataset(cfg.test_npz, context_len=CTX)
        pts = []
        for f in FRACS:
            sens, spec = rollout(model, test, f, scale)
            pts.append((sens, spec))
            print(f"[seed {seed}] frac {f:+.3f}: sens={sens:.4f} spec={spec:.4f}", flush=True)
        auc = controllability_auc(pts)
        results[seed] = (auc, pts)
        print(f"[seed {seed}] IRL-reward controllability AUC={auc:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()

    with open("irl_reward_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "frac", "sens", "spec", "auc"])
        for seed, (auc, pts) in results.items():
            for fr, (sn, sp) in zip(FRACS, pts):
                w.writerow([seed, fr, round(sn, 4), round(sp, 4), round(auc, 6)])
    aucs = [a for a, _ in results.values()]
    print(f"\nIRL-reward AUC mean={np.mean(aucs):.4f} sd={np.std(aucs, ddof=1):.4f} (hand-set: 0.7688)", flush=True)
