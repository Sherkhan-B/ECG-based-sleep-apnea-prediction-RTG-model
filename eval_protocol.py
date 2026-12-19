"""
eval_protocol.py — fast, batched RTG-sweep evaluation of a trained Decision Transformer
under two rollout protocols.

  protocol="paper"  reproduces test.run_rollout (verified to 3 decimals on
                    checkpoint/dt_final_noaug.pth): the return-to-go is decremented by
                    the reward of the TRUE label (paper Eq. 5), every minute sees a
                    60-step window zero-padded at the start of a recording, and the
                    action history lags the states by one step.
  protocol="fixed"  deployable: the requested target is held constant (no labels), the
                    window holds only the recording's real history, and each state is
                    paired with its own action, as in training.

All recordings are rolled out in parallel (one batch row per recording): a few seconds
per target on a laptop GPU instead of ~40 s.
"""
import numpy as np
import torch

CTX, PAD = 60, 61                                      # context length; left padding of the buffers
REW = np.array([[1.0, -1.0], [-10.0, 10.0]])           # REW[label, action] = data_prep.compute_clinical_reward
_TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def controllability_auc(points):
    """(sensitivity, specificity) points -> area under the polyline anchored at (0,0), (1,1)."""
    pts = sorted((1 - sp, se) for se, sp in points)
    return float(_TRAPZ([0.0] + [y for _, y in pts] + [1.0], [0.0] + [x for x, _ in pts] + [1.0]))


class Rollout:
    """A test set laid out as (recording, minute) buffers for batched rollouts."""

    def __init__(self, states, labels, timesteps, rtg_scale, device):
        self.dev, self.rtg_scale = device, rtg_scale
        starts = np.where(timesteps == 0)[0]
        ends = np.r_[starts[1:], len(timesteps)]
        self.rows = [np.arange(s, e) for s, e in zip(starts, ends)]    # original row indices per recording
        self.lens = ends - starts
        self.B, self.L = len(starts), int(self.lens.max())
        self.S = torch.zeros((self.B, PAD + self.L, states.shape[1]), device=device)
        self.Y = np.zeros((self.B, self.L), dtype=int)
        for b, r in enumerate(self.rows):
            self.S[b, PAD:PAD + len(r)] = torch.as_tensor(states[r], dtype=torch.float32, device=device)
            self.Y[b, :len(r)] = labels[r]
        self.T = torch.zeros((self.B, PAD + self.L), dtype=torch.long, device=device)
        self.T[:, PAD:] = torch.arange(self.L, device=device).clamp(max=1999)
        self.mask = np.arange(self.L)[None, :] < self.lens[:, None]

    @torch.no_grad()
    def run(self, model, target, protocol="fixed", thr=None):
        """One sweep point -> (dict(sens, spec, acc), predictions in the ORIGINAL row order).
        thr: alarm when P(alarm) >= thr instead of the arg-max (threshold sweeps of the DT)."""
        model.eval()
        B, dev = self.B, self.dev
        G = torch.zeros((B, PAD + self.L, 1), device=dev)
        A = torch.zeros((B, PAD + self.L), dtype=torch.long, device=dev)
        cur = np.full(B, float(target))
        preds = np.zeros((B, self.L), dtype=int)
        for t in range(self.L):
            i = PAD + t
            G[:, i, 0] = torch.as_tensor(np.clip(cur / self.rtg_scale, -1, 1), dtype=torch.float32, device=dev)
            if protocol == "paper":
                sl, a_w = slice(i - CTX + 1, i + 1), A[:, i - CTX:i]       # zero-padded, actions one step behind
            else:
                k = min(t + 1, CTX)
                sl = slice(i - k + 1, i + 1)
                a_w = A[:, sl]                                              # current slot is a placeholder (masked)
            logits = model(self.S[:, sl], a_w, G[:, sl], self.T[:, sl])[:, -1]
            a = torch.argmax(logits, -1) if thr is None else (torch.softmax(logits, -1)[:, 1] >= thr).long()
            A[:, i] = a
            preds[:, t] = a.cpu().numpy()
            if protocol == "paper":                                         # Eq. (5): uses the true label
                cur = np.where(t < self.lens, cur - REW[self.Y[:, t], preds[:, t]], cur)
        yp, yt = preds[self.mask], self.Y[self.mask]
        tp, tn = int(((yp == 1) & (yt == 1)).sum()), int(((yp == 0) & (yt == 0)).sum())
        fp, fn = int(((yp == 1) & (yt == 0)).sum()), int(((yp == 0) & (yt == 1)).sum())
        flat = np.zeros(int(self.lens.sum()), dtype=int)
        for b, r in enumerate(self.rows):
            flat[r] = preds[b, :len(r)]
        return dict(sens=tp / (tp + fn), spec=tn / (tn + fp), acc=(tp + tn) / len(yt)), flat
