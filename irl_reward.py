"""
irl_reward.py — learn the asymmetric clinical reward (TP/TN/FP/FN) from expert
demonstrations via Maximum-Entropy IRL, replacing the handcrafted +10/+1/-1/-10.

Formulation. Each minute is a one-step decision (contextual bandit): state s,
expert action a in {0,1} (clinician's alarm decision), and p = P(apnea|s) from a
calibrated probabilistic model. The reward depends only on (action, truth):
    E[r | a=1] = p*w_TP + (1-p)*w_FP        (alarm)
    E[r | a=0] = p*w_FN + (1-p)*w_TN        (stay quiet)
MaxEnt IRL assumes experts act via a Boltzmann policy on the advantage:
    pi(a=1|s) = sigmoid( (E[r|a=1] - E[r|a=0]) / T )
so fitting w by MLE on expert actions IS logistic regression whose features are
(p, 1-p). For a one-step problem MaxEnt IRL has no forward-RL inner loop — this
is exact, not an approximation.

Identifiability (important). The advantage is
    dQ = p*(w_TP - w_FN) + (1-p)*(w_FP - w_TN)
so decisions identify only two contrasts, up to a shared scale (temperature) and
an additive shift:
    c1 = w_TP - w_FN   (net value of alarming when apnea is truly present)
    c2 = w_TN - w_FP   (net value of staying quiet when truly normal)
The absolute 4-tuple is NOT identifiable from decisions alone. We resolve the
scale+shift with L2 (min-norm solution) and optional clinical sign priors, and we
report c1, c2 as the trustworthy quantities.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RewardModel(nn.Module):
    """4 learnable reward scalars + Boltzmann decision policy."""
    def __init__(self, temperature=1.0, sign_prior=True):
        super().__init__()
        self.w = nn.Parameter(torch.tensor([1.0, 0.1, -0.1, -1.0]))  # init [TP, TN, FP, FN]
        self.T = temperature
        self.sign_prior = sign_prior         # enforce TP,TN >= 0 ; FP,FN <= 0

    def rewards(self):
        w = self.w
        if self.sign_prior:                  # soft-project onto clinical signs
            w = torch.stack([F.softplus(w[0]),  F.softplus(w[1]),
                             -F.softplus(w[2]), -F.softplus(w[3])])
        return w                             # (4,) = [w_TP, w_TN, w_FP, w_FN]

    def forward(self, p):                    # p: (N,) = P(apnea|s)
        w_TP, w_TN, w_FP, w_FN = self.rewards()
        q_alarm = p * w_TP + (1 - p) * w_FP  # (N,) E[r|a=1]
        q_quiet = p * w_FN + (1 - p) * w_TN  # (N,) E[r|a=0]
        return (q_alarm - q_quiet) / self.T  # (N,) logit of pi(a=1|s)


def fit_maxent_irl(p, a_expert, epochs=500, lr=0.05, l2=1e-3, temperature=1.0):
    """
    p        : (N,) P(apnea|s) from a CALIBRATED model — NOT the hard label. The
               spread of p on borderline minutes is what makes the costs
               identifiable; a perfect 0/1 p makes the MLE degenerate.
    a_expert : (N,) expert alarm decisions in {0,1} (ideally clinician decisions;
               if only diagnostic labels exist, use them as a and get p from an
               INDEPENDENT probabilistic model such as the LogisticRegression
               baseline already trained in data_prep.generate_synthetic_agents).

    Returns the anchored 4-tuple plus the two identifiable contrasts.
    """
    p = torch.as_tensor(p, dtype=torch.float32)
    a = torch.as_tensor(a_expert, dtype=torch.float32)
    model = RewardModel(temperature=temperature)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(p)                                 # (N,)
        loss = bce(logits, a) + l2 * (model.w ** 2).sum()  # MLE + min-norm (fixes scale/shift)
        loss.backward()
        opt.step()
    with torch.no_grad():
        w_TP, w_TN, w_FP, w_FN = [x.item() for x in model.rewards()]
    return {
        "w_TP": w_TP, "w_TN": w_TN, "w_FP": w_FP, "w_FN": w_FN,
        "c1_apnea_gain":  w_TP - w_FN,     # identifiable
        "c2_normal_gain": w_TN - w_FP,     # identifiable
        "fn_fp_cost_ratio": (abs(w_FN) / abs(w_FP)) if w_FP else float("inf"),
    }


def make_reward_fn(w):
    """Return a compute_clinical_reward-compatible callable from learned weights.
    Drop into data_prep/test in place of the hardcoded +10/+1/-1/-10 function."""
    def compute_clinical_reward(pred, truth):
        if   pred == 1 and truth == 1: return w["w_TP"]
        elif pred == 0 and truth == 0: return w["w_TN"]
        elif pred == 1 and truth == 0: return w["w_FP"]
        else:                          return w["w_FN"]   # pred == 0 and truth == 1
    return compute_clinical_reward
