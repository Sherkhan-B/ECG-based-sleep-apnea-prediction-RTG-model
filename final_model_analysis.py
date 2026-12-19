"""
final_model_analysis.py — everything the paper's Results section still needs from
the FINAL model (no_random_aug, seed 42):

  1. retrain deterministically, save weights -> checkpoint/dt_final_noaug.pth
  2. parameter count + per-minute inference latency (GPU and CPU)
  3. full RTG sweep with PER-MINUTE prediction dump -> final_model_preds.csv
     (episode = patient; episode boundaries from timesteps==0)
  4. per-episode qualitative table -> final_model_per_patient.csv
     (episode length, apnea minutes, Apnea-ECG class A/B/C, sens/spec at each RTG)

Run:  .venv/Scripts/ablation_python.exe -u final_model_analysis.py
"""
import csv
import time
import numpy as np
import torch

from ablation import ABLATIONS, train_variant
from dataset import DecisionTransformerDataset
from data_prep import compute_clinical_reward

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RTGS = [5000.0, 3000.0, 1000.0, 0.0, -1000.0, -3000.0]
CTX = 60


def rollout_with_dump(model, ds, raw_target, rtg_scale, device):
    """test.run_rollout logic + per-minute record of (episode, t_in_ep, pred, label)."""
    model.eval()
    n = len(ds.states)
    state_shape = tuple(ds.states.shape[1:])
    sh = torch.zeros((1, CTX, *state_shape), device=device)
    ah = torch.zeros((1, CTX), dtype=torch.long, device=device)
    rh = torch.zeros((1, CTX, 1), device=device)
    th = torch.zeros((1, CTX), dtype=torch.long, device=device)
    cur = raw_target
    ep = -1
    recs = []
    with torch.no_grad():
        for t in range(n):
            safe_t = int(ds.timesteps[t])
            if safe_t == 0:                                   # new patient
                ep += 1
                sh = torch.zeros((1, CTX, *state_shape), device=device)
                ah = torch.zeros((1, CTX), dtype=torch.long, device=device)
                rh = torch.zeros((1, CTX, 1), device=device)
                th = torch.zeros((1, CTX), dtype=torch.long, device=device)
                cur = raw_target
            safe_t = min(safe_t, model.embed_timestep.num_embeddings - 1)
            s = ds.states[t].to(device)
            y = int(ds.actions[t])
            nr = max(-1.0, min(1.0, cur / rtg_scale))
            sh = torch.cat([sh[:, 1:], s.unsqueeze(0).unsqueeze(0)], dim=1)
            rh = torch.cat([rh[:, 1:], torch.tensor([[[nr]]], device=device)], dim=1)
            th = torch.cat([th[:, 1:], torch.tensor([[safe_t]], device=device)], dim=1)
            pred = int(torch.argmax(model(sh, ah, rh, th)[0, -1]))
            ah = torch.cat([ah[:, 1:], torch.tensor([[pred]], device=device)], dim=1)
            cur -= compute_clinical_reward(pred, y)
            recs.append((ep, safe_t, pred, y))
    return recs


if __name__ == "__main__":
    print(f"device: {DEV}", flush=True)

    # ── 1. deterministic retrain of the final config ─────────────────────────
    cfg = next(c for c in ABLATIONS if c.name == "no_random_aug")
    t0 = time.time()
    model, dim = train_variant(cfg, epochs=10, seed=42)
    print(f"retrained no_random_aug (state_dim={dim}) in {(time.time()-t0)/60:.1f} min", flush=True)
    torch.save(model.state_dict(), "checkpoint/dt_final_noaug.pth")

    # ── 2. complexity ─────────────────────────────────────────────────────────
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}", flush=True)
    test = DecisionTransformerDataset(cfg.test_npz, context_len=CTX)
    ss = tuple(test.states.shape[1:])
    for dev in ([("cuda")] if DEV == "cuda" else []) + ["cpu"]:
        m = model.to(dev)
        sh = torch.zeros((1, CTX, *ss), device=dev); ah = torch.zeros((1, CTX), dtype=torch.long, device=dev)
        rh = torch.zeros((1, CTX, 1), device=dev);   th = torch.zeros((1, CTX), dtype=torch.long, device=dev)
        with torch.no_grad():
            for _ in range(5):
                m(sh, ah, rh, th)
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(50):
                m(sh, ah, rh, th)
            if dev == "cuda":
                torch.cuda.synchronize()
        print(f"latency per minute-step [{dev}]: {(time.time()-t0)/50*1000:.2f} ms", flush=True)
    model = model.to(DEV)

    # ── 3. sweep with per-minute dump ─────────────────────────────────────────
    rtg_scale = float(np.load("data/rtg_scale.npy")[0])
    rows = []
    for rt in RTGS:
        t0 = time.time()
        recs = rollout_with_dump(model, test, rt, rtg_scale, DEV)
        tp = sum(1 for _, _, p, y in recs if p == 1 and y == 1)
        tn = sum(1 for _, _, p, y in recs if p == 0 and y == 0)
        fp = sum(1 for _, _, p, y in recs if p == 1 and y == 0)
        fn = sum(1 for _, _, p, y in recs if p == 0 and y == 1)
        print(f"RTG {rt:+6.0f}: sens={tp/(tp+fn):.4f} spec={tn/(tn+fp):.4f} ({time.time()-t0:.0f}s)", flush=True)
        rows += [(int(rt), ep, t, p, y) for ep, t, p, y in recs]
    with open("final_model_preds.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rtg", "episode", "t", "pred", "label"])
        w.writerows(rows)

    # ── 4. per-episode (per-patient) qualitative table ────────────────────────
    import collections
    by_ep = collections.defaultdict(lambda: collections.defaultdict(list))
    for rt, ep, t, p, y in rows:
        by_ep[ep][rt].append((p, y))
    with open("final_model_per_patient.csv", "w", newline="") as f:
        w = csv.writer(f)
        hdr = ["episode", "minutes", "apnea_minutes", "class"]
        for rt in RTGS:
            hdr += [f"sens@{int(rt)}", f"spec@{int(rt)}"]
        w.writerow(hdr)
        for ep in sorted(by_ep):
            any_rt = by_ep[ep][int(RTGS[0])]
            n_min = len(any_rt); n_ap = sum(y for _, y in any_rt)
            # official Apnea-ECG class defs: A >= 100 apnea min, B 5-99, C < 5
            cls = "A" if n_ap >= 100 else ("B" if n_ap >= 5 else "C")
            row = [ep, n_min, n_ap, cls]
            for rt in RTGS:
                pr = by_ep[ep][int(rt)]
                tp = sum(1 for p, y in pr if p == 1 and y == 1); fn = sum(1 for p, y in pr if p == 0 and y == 1)
                tn = sum(1 for p, y in pr if p == 0 and y == 0); fp = sum(1 for p, y in pr if p == 1 and y == 0)
                row += [round(tp / (tp + fn), 4) if tp + fn else "", round(tn / (tn + fp), 4) if tn + fp else ""]
            w.writerow(row)
    print("wrote final_model_preds.csv + final_model_per_patient.csv", flush=True)
