"""
rr_encoder.py — multi-minute ECG encoder: each minute -> an out-of-sample apnea logit.

A small 1-D CNN reads the 4 Hz RR-interval and R-amplitude series (rr_features.py)
of the W minutes that END at the current minute — causal, like the DT rollout — and
outputs an apnea logit. Multi-minute RR/R-amplitude series are the input of most
single-lead detectors in the literature; the 44 handcrafted features only see the
current minute (plus a 5-minute spectral/EDR context).

Leakage control (the logit becomes part of the DT state, and the DT's demonstrators
are fit on that state):
  * released recordings: 5-fold leave-recordings-out CROSS-FITTING, so every training
    minute gets the logit of models that never saw its recording;
  * withheld recordings: models trained on all 35 released recordings;
  * every logit is the mean of 3 seeds; the window variant and the epoch count are
    chosen on the cross-fitted AUC only (the withheld set plays no part in selection).

Output: data/rr_cnn_logits.npz (<rec> -> per-minute logits), rr_cnn_cv.csv (per-epoch
cross-fitted curve of every variant), checkpoint/rr_cnn/full_s{seed}.pth
Resumable: each variant's cross-fitting is cached in data/rr_cnn_cv_<mode><W>.npz as soon
as it finishes, so an interrupted run only repeats the unfinished variant.

Run:  .venv/Scripts/ablation_python.exe -u rr_encoder.py                      # all variants
      .venv/Scripts/ablation_python.exe -u rr_encoder.py --variants causal:5   # one variant
      .venv/Scripts/ablation_python.exe -u rr_encoder.py --variants causal:5 centered:5 --cv-only
                                                     # compare variants without rewriting outputs
"""
import argparse
import csv
import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from rr_features import TRAIN, TEST
from train import set_seed

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SER = np.load("data/rr_series.npz")
FS = float(SER["fs"][0])
PER_MIN = int(60 * FS)
VARIANTS = [("causal", 5), ("causal", 10), ("centered", 5)]   # centered = 2-min look-ahead, reported only
SEEDS = (0, 1, 2)
EPOCHS = 40
BS = 256


def minute_windows(rec, mode, W):
    """(n_min, 2, W*PER_MIN): RR (s) and window-normalised R-amplitude around each labelled minute."""
    rr, amp, n = SER[f"{rec}_rr"], SER[f"{rec}_amp"], len(SER[f"{rec}_labels"])
    shift = 1 if mode == "causal" else (W + 1) // 2                  # causal: minutes t-W+1..t
    end = (np.arange(n) + shift) * PER_MIN
    idx = np.clip(end[:, None] - W * PER_MIN + np.arange(W * PER_MIN)[None, :], 0, len(rr) - 1)
    a = amp[idx]
    return np.stack([rr[idx], a / np.median(a, axis=1, keepdims=True)], axis=1).astype(np.float32)


def build(records, mode, W):
    X = np.concatenate([minute_windows(r, mode, W) for r in records])
    y = np.concatenate([SER[f"{r}_labels"] for r in records]).astype(np.float32)
    g = np.concatenate([np.full(len(SER[f"{r}_labels"]), i) for i, r in enumerate(records)])
    return X, y, g


class RRNet(nn.Module):
    """~0.1M-parameter 1-D CNN; global average pooling makes it window-length agnostic."""
    def __init__(self, ch=(32, 32, 64, 64, 128), k=(11, 11, 9, 9, 7), p_drop=0.5):
        super().__init__()
        layers, c_in = [nn.BatchNorm1d(2)], 2
        for i, (c, kk) in enumerate(zip(ch, k)):
            layers += [nn.Conv1d(c_in, c, kk, padding=kk // 2), nn.BatchNorm1d(c), nn.ReLU()]
            if i < len(ch) - 1:
                layers.append(nn.MaxPool1d(2))
            c_in = c
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(c_in, 1))

    def forward(self, x):                                    # x: (B, 2, L)
        return self.head(self.features(x)).squeeze(-1)       # (B,) apnea logit


@torch.no_grad()
def predict(model, X):
    model.eval()
    return torch.cat([model(X[i:i + 1024]) for i in range(0, len(X), 1024)]).cpu().numpy()


def fit(X, y, epochs, seed, X_eval=None):
    """Train one CNN (constant LR after a 1-epoch warm-up, so the model after epoch e equals
    an e-epoch run). Returns the model and, if X_eval is given, its logits after every epoch."""
    set_seed(seed)
    model = RRNet().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    steps_per_ep = int(np.ceil(len(y) / BS))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / steps_per_ep))
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((y == 0).sum() / (y == 1).sum(), device=DEV))
    yt = torch.from_numpy(y).to(DEV)
    curve = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(yt), device=DEV)
        for b in range(0, len(yt), BS):
            j = perm[b:b + BS]
            xb = X[j] * (1 + 0.05 * torch.randn(len(j), 2, 1, device=DEV))   # mild per-window scaling
            xb = xb + 0.01 * torch.randn_like(xb)                               # and noise
            loss = crit(model(xb), yt[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if X_eval is not None:
            curve.append(predict(model, X_eval))
    return model, curve


def crossfit(X, y, g):
    """Seed-averaged out-of-fold logits after every epoch: (EPOCHS, N)."""
    oof = np.zeros((EPOCHS, len(y)), dtype=np.float32)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(np.zeros(len(y)), y, g)
    for k, (tr, va) in enumerate(folds):
        tr_t, va_t = torch.from_numpy(tr).to(DEV), torch.from_numpy(va).to(DEV)
        for s in SEEDS:
            _, curve = fit(X[tr_t], y[tr], EPOCHS, s, X_eval=X[va_t])
            oof[:, va] += np.stack(curve) / len(SEEDS)
        print(f"    fold {k + 1}/5: {len(np.unique(g[va]))} held-out recordings, "
              f"AUC after {EPOCHS} epochs {roc_auc_score(y[va], oof[-1, va]):.4f}", flush=True)
    return oof


def metrics(y, logit):
    p = logit > 0                                            # sigmoid(logit) >= 0.5
    return dict(auc=roc_auc_score(y, logit), acc=(p == y).mean(), sens=p[y == 1].mean(), spec=1 - p[y == 0].mean())


def cv_variant(mode, W):
    """Cross-fit one window variant -> (per-epoch AUC, 3-epoch smoothed AUC, chosen epochs, OOF logits).
    Cached in data/rr_cnn_cv_<mode><W>.npz once complete."""
    path = f"data/rr_cnn_cv_{mode}{W}.npz"
    if os.path.exists(path):
        d = np.load(path)
        print(f"[{mode} {W} min] cached: chosen epochs {int(d['epochs'])}, "
              f"cross-fitted AUC {d['auc'][int(d['epochs']) - 1]:.4f}", flush=True)
        return d["auc"], d["smooth"], int(d["epochs"]), d["oof"]
    print(f"\n=== {mode} window, {W} min ===", flush=True)
    X, y, g = build(TRAIN, mode, W)
    Xd = torch.from_numpy(X).to(DEV)
    del X                                                    # keep host memory low
    oof = crossfit(Xd, y, g)
    del Xd
    torch.cuda.empty_cache()
    aucs = np.array([roc_auc_score(y, oof[e]) for e in range(EPOCHS)])
    smooth = np.array([aucs[max(0, e - 1):e + 2].mean() for e in range(EPOCHS)])   # 3-epoch mean
    e_star = int(np.argmax(smooth))
    m = metrics(y, oof[e_star])
    print(f"[{mode} {W} min] chosen epochs {e_star + 1}: cross-fitted AUC {m['auc']:.4f} | at 0.5: "
          f"acc {m['acc']:.3f} sens {m['sens']:.3f} spec {m['spec']:.3f}", flush=True)
    np.savez(path, auc=aucs, smooth=smooth, epochs=np.array(e_star + 1), oof=oof[e_star])
    return aucs, smooth, e_star + 1, oof[e_star]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Cross-fitted RR/R-amplitude encoder (see module docstring).")
    ap.add_argument("--variants", nargs="*", default=[f"{m}:{w}" for m, w in VARIANTS],
                    help="window variants as mode:minutes, e.g. causal:5 causal:10 centered:5")
    ap.add_argument("--cv-only", action="store_true",
                    help="stop after the cross-fitted comparison; logits and checkpoints are left untouched")
    args = ap.parse_args()
    variants = [(v.split(":")[0], int(v.split(":")[1])) for v in args.variants]
    os.makedirs("checkpoint/rr_cnn", exist_ok=True)
    print(f"device: {DEV}", flush=True)

    # ── 1. cross-fitted comparison of window variants (released recordings only) ──────
    rows, best = [], None
    for mode, W in variants:
        aucs, smooth, E, oof = cv_variant(mode, W)
        rows += [(mode, W, e + 1, round(float(aucs[e]), 5)) for e in range(EPOCHS)]
        if mode == "causal" and (best is None or smooth[E - 1] > best["score"]):
            best = dict(score=smooth[E - 1], mode=mode, W=W, epochs=E, oof=oof,
                        m=dict(auc=float(aucs[E - 1])))
    with open("rr_cnn_cv.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "window_min", "epoch", "crossfit_auc"])
        w.writerows(rows)
    print(f"\nselected: {best['mode']} {best['W']}-min window, {best['epochs']} epochs "
          f"(cross-fitted AUC {best['m']['auc']:.4f})", flush=True)
    if args.cv_only:
        print("--cv-only: data/rr_cnn_logits.npz and checkpoints left untouched", flush=True)
        raise SystemExit

    # ── 2. fit on all released recordings -> withheld logits ─────────────────────────
    Xtr, ytr, _ = build(TRAIN, best["mode"], best["W"])
    Xte, yte, _ = build(TEST, best["mode"], best["W"])
    Xtr, Xte = torch.from_numpy(Xtr).to(DEV), torch.from_numpy(Xte).to(DEV)
    test_logit = np.zeros(len(yte), dtype=np.float32)
    for s in SEEDS:
        model, _ = fit(Xtr, ytr, best["epochs"], s)
        torch.save(model.state_dict(), f"checkpoint/rr_cnn/full_s{s}.pth")
        test_logit += predict(model, Xte) / len(SEEDS)
    m = metrics(yte, test_logit)
    print(f"withheld set (CNN alone, threshold 0.5): AUC {m['auc']:.4f} acc {m['acc']:.3f} "
          f"sens {m['sens']:.3f} spec {m['spec']:.3f}", flush=True)

    # ── 3. per-record logits: out-of-fold for released, full-fit for withheld ────────
    out, i = {}, 0
    for r in TRAIN:
        n = len(SER[f"{r}_labels"]); out[r] = best["oof"][i:i + n]; i += n
    i = 0
    for r in TEST:
        n = len(SER[f"{r}_labels"]); out[r] = test_logit[i:i + n]; i += n
    np.savez("data/rr_cnn_logits.npz", **out, mode=np.array(best["mode"]),
             window_min=np.array(best["W"]), epochs=np.array(best["epochs"]))
    print("saved data/rr_cnn_logits.npz", flush=True)
