"""
rr_study.py — does the multi-minute ECG encoder improve the DT's sensitivity/specificity
trade-off?

Trains the final-model recipe (fixed crop, three demonstrators, focal loss; every
hyperparameter as in ablation.train_variant) on three state representations, five
seeds each, and evaluates every checkpoint under both rollout protocols of
eval_protocol.py, next to a threshold on a fixed trained classifier with the same state:

  hand44     44 handcrafted features (= the paper's final model, no_random_aug)
  hand44_rr  44 handcrafted + cross-fitted RR/R-amplitude CNN logit (45-d)
  rr_only    the CNN logit alone (1-d; demonstrators as for hand44_rr)

Resumable: (config, seed) pairs already in rr_study_results.csv are skipped.
Checkpoints: checkpoint/rr_study/<config>_s<seed>.pth; summary: rr_study_summary.txt

Run AFTER prep_rr_states.py:
    .venv/Scripts/ablation_python.exe -u rr_study.py             # train + evaluate + summary
    .venv/Scripts/ablation_python.exe -u rr_study.py --summary   # summary only
"""
import argparse
import csv
import os
import time
import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_rel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from ablation import ArrayDTDataset
from eval_protocol import Rollout, controllability_auc
from model import DecisionTransformer
from train import FocalLoss, set_seed

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CTX = 60
SEEDS = [42, 0, 1, 2, 3]
TARGETS = [5000, 3000, 1000, 0, -1000, -3000]                             # the paper's sweep
DENSE = [-5770, -4000, -3000, -2000, -1000, 0, 500, 1000, 1500, 2000, 3000, 4000, 5000, 5770]
CONFIGS = {
    "hand44":    dict(train="data/processed_train_dataset_fixedcrop.npz",
                      test="data/processed_test_dataset.npz", cols=None),
    "hand44_rr": dict(train="data/processed_train_dataset_rr.npz",
                      test="data/processed_test_dataset_rr.npz", cols=None),
    "rr_only":   dict(train="data/processed_train_dataset_rr.npz",
                      test="data/processed_test_dataset_rr.npz", cols=[44]),
}
BASELINE_OF = {"hand44": "LR on hand44 state", "hand44_rr": "LR on hand44_rr state", "rr_only": "RR CNN alone"}
RESULTS, SUMMARY = "rr_study_results.csv", "rr_study_summary.txt"


def load(cfg):
    tr, te = np.load(cfg["train"]), np.load(cfg["test"])
    cols = cfg["cols"] if cfg["cols"] is not None else slice(None)
    train = dict(states=tr["states"][:, cols], actions=tr["actions"], rtgs=tr["rtgs"], timesteps=tr["timesteps"])
    test = dict(states=np.nan_to_num(te["states"][:, cols], nan=0.0, posinf=0.0, neginf=0.0),
                labels=te["actions"].astype(int), timesteps=te["timesteps"])
    return train, test


def train_dt(train, seed, epochs=10):
    """ablation.train_variant, step for step, on in-memory arrays."""
    set_seed(seed)
    ds = ArrayDTDataset(train["states"], train["actions"], train["rtgs"], train["timesteps"], CTX)
    dl = DataLoader(ds, batch_size=16, shuffle=True, num_workers=0, pin_memory=True)
    model = DecisionTransformer(state_dim=ds.states.shape[1], max_ep_len=2000).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    total = epochs * len(dl); warm = int(0.1 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    lab = ds.actions.numpy()
    w = torch.tensor([np.sqrt(len(lab) / (lab == 0).sum()), np.sqrt(len(lab) / (lab == 1).sum())],
                     dtype=torch.float32, device=DEV)
    criterion = FocalLoss(alpha=w, gamma=2.0)
    model.train()
    for _ in range(epochs):
        for s, a, r, t in dl:
            s, a, r, t = s.to(DEV), a.to(DEV), r.to(DEV), t.to(DEV)
            opt.zero_grad()
            loss = criterion(model(s, a, r, t).reshape(-1, 2), a.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    return model


def run_study():
    os.makedirs("checkpoint/rr_study", exist_ok=True)
    rtg_scale = float(np.load("data/rtg_scale.npy")[0])
    n_rows = len(TARGETS) + len(DENSE)
    done = set()
    if os.path.exists(RESULTS):
        cnt = pd.read_csv(RESULTS).groupby(["config", "seed"]).size()
        done = set(cnt[cnt == n_rows].index)
        print(f"Resuming: {len(done)} (config, seed) runs already complete.", flush=True)
    data = {name: load(cfg) for name, cfg in CONFIGS.items()}
    rolls = {name: Rollout(te["states"], te["labels"], te["timesteps"], rtg_scale, DEV) for name, (_, te) in data.items()}
    new = not os.path.exists(RESULTS)
    with open(RESULTS, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["config", "seed", "protocol", "target", "sens", "spec", "acc"]); f.flush()
        for seed in SEEDS:                                   # seed-major: paired comparisons fill in early
            for name in CONFIGS:
                if (name, seed) in done:
                    print(f"[seed {seed}] {name:9s} SKIP (done)", flush=True)
                    continue
                t0 = time.time()
                model = train_dt(data[name][0], seed)
                torch.save(model.state_dict(), f"checkpoint/rr_study/{name}_s{seed}.pth")
                rows = [("paper", g, rolls[name].run(model, g, "paper")[0]) for g in TARGETS]
                rows += [("fixed", g, rolls[name].run(model, g, "fixed")[0]) for g in DENSE]
                w.writerows([[name, seed, p, g, round(m["sens"], 5), round(m["spec"], 5), round(m["acc"], 5)]
                             for p, g, m in rows])
                f.flush()                                     # all rows of a run land together
                pa = controllability_auc([(m["sens"], m["spec"]) for p, g, m in rows if p == "paper"])
                fx = controllability_auc([(m["sens"], m["spec"]) for p, g, m in rows if p == "fixed" and g in TARGETS])
                print(f"[seed {seed}] {name:9s} cAUC paper {pa:.4f} | fixed {fx:.4f} ({time.time() - t0:.0f}s)", flush=True)
                del model
                torch.cuda.empty_cache()


def baselines():
    """Withheld-set probabilities of a threshold-swept classifier fitted on the DT's own training states."""
    probs = {}
    for name in ("hand44", "hand44_rr"):
        train, test = load(CONFIGS[name])
        n = len(train["actions"]) // 3                                         # Perfect block: actions = labels
        X = np.nan_to_num(train["states"][:n], nan=0.0, posinf=0.0, neginf=0.0)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X, train["actions"][:n])
        probs[BASELINE_OF[name]] = clf.predict_proba(test["states"])[:, 1]
    _, test = load(CONFIGS["rr_only"])
    probs[BASELINE_OF["rr_only"]] = test["states"][:, 0]                       # the CNN logit itself
    return probs, test["labels"]


def summary():
    df = pd.read_csv(RESULTS)
    cfgs = [c for c in CONFIGS if c in set(df.config)]
    lines = []
    out = lambda s="": (print(s, flush=True), lines.append(s))

    def caucs(protocol, targets):
        res = {}
        for (c, s), g in df[(df.protocol == protocol) & df.target.isin(targets)].groupby(["config", "seed"]):
            res.setdefault(c, {})[s] = controllability_auc(list(zip(g.sens, g.spec)))
        return res

    for label, protocol, targets in [("paper protocol, 6 targets", "paper", TARGETS),
                                     ("fixed protocol, 6 targets", "fixed", TARGETS),
                                     ("fixed protocol, 14 targets", "fixed", DENSE)]:
        res = caucs(protocol, targets)
        out(f"\nControllability AUC — {label} (mean ± sd over seeds)")
        for c in cfgs:
            v = np.array([res[c][s] for s in sorted(res[c])])
            line = f"  {c:10s} {v.mean():.4f} ± {(v.std(ddof=1) if len(v) > 1 else 0):.4f} (n={len(v)})"
            common = sorted(set(res[c]) & set(res.get("hand44", {})))
            if c != "hand44" and len(common) > 1:
                a, b = np.array([res[c][s] for s in common]), np.array([res["hand44"][s] for s in common])
                line += (f" | vs hand44 {np.mean(a - b):+.4f} ± {np.std(a - b, ddof=1):.4f}, "
                         f"{int((a > b).sum())}/{len(common)} seeds up, paired p={ttest_rel(a, b).pvalue:.3g}")
            out(line)

    for protocol in ("fixed", "paper"):
        m = df[(df.protocol == protocol) & df.target.isin(TARGETS)].groupby(["config", "target"])[["sens", "spec", "acc"]].mean()
        out(f"\nOperating points, {protocol} protocol (seed means): target: sens/spec/acc")
        for c in cfgs:
            out(f"  {c:10s} " + " | ".join(f"{g:+d}: {m.loc[(c, g), 'sens']:.3f}/{m.loc[(c, g), 'spec']:.3f}/"
                                           f"{m.loc[(c, g), 'acc']:.3f}" for g in TARGETS))

    dense = df[(df.protocol == "fixed") & df.target.isin(DENSE)].groupby(["config", "target"])[["sens", "spec", "acc"]].mean()
    out("\nMost accurate request, fixed protocol (seed means over the 14-target sweep)")
    for c in cfgs:
        g = dense.loc[c]["acc"].idxmax()
        out(f"  {c:10s} g0={g:+d}: acc {dense.loc[(c, g), 'acc']:.3f} sens {dense.loc[(c, g), 'sens']:.3f} "
            f"spec {dense.loc[(c, g), 'spec']:.3f}")

    probs, y = baselines()
    fixed = df[(df.protocol == "fixed") & df.target.isin(TARGETS)].groupby(["config", "target"])[["sens", "spec"]].mean()
    out("\nThreshold on a fixed trained classifier with the SAME state (withheld set) vs the DT (fixed protocol)")
    for c in cfgs:
        p = probs[BASELINE_OF[c]]
        fpr, tpr, _ = roc_curve(y, p)
        dt = [(fixed.loc[(c, g), "sens"], fixed.loc[(c, g), "spec"]) for g in TARGETS]
        thr = [(float(np.interp(1 - sp, fpr, tpr)), sp) for _, sp in dt]       # threshold sens at the DT's specs
        out(f"  {c:10s} baseline '{BASELINE_OF[c]}': ROC-AUC {roc_auc_score(y, p):.4f} | matched-point area: "
            f"DT {controllability_auc(dt):.4f} vs threshold {controllability_auc(thr):.4f}")
        out("             sens at the DT's specificities (DT / threshold): " +
            " | ".join(f"spec {sp:.2f}: {se:.3f}/{ts:.3f}" for (se, sp), (ts, _) in zip(dt, thr)))
    with open(SUMMARY, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {SUMMARY}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="RR/R-amplitude encoder study (see module docstring).")
    ap.add_argument("--summary", action="store_true", help="only print/write the summary of existing results")
    args = ap.parse_args()
    if not args.summary:
        print(f"device: {DEV}", flush=True)
        run_study()
    summary()
