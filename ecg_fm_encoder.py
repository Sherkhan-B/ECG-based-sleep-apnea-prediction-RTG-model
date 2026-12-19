"""
ecg_fm_encoder.py — Foundation-model ECG embeddings for the Decision Transformer.

Replaces the 44 handcrafted per-minute features (HRV + morphology + spectral/EDR)
with representations from a pretrained ECG foundation model (ECG-FM / wav2vec2-CMSC,
ST-MEM, ECGFounder, ...). Three integration tiers, cheapest -> most powerful:

  Tier 0  frozen FM, mean-pool 6 chunks OFFLINE  -> state = (fm_dim,)
          DT unchanged; just set state_dim = fm_dim. Best for a first result.
  Tier 1  frozen FM precomputed + LEARNED chunk aggregator in-graph   [recommended]
          -> state = (n_chunks, fm_dim); model.embed_state = ChunkStateEmbed(...)
  Tier 2  fine-tune the FM end-to-end
          -> state = (n_chunks, L) raw ECG; model.embed_state = FMStateEncoder(...)

Efficiency: the FM is the expensive part. Freeze it and precompute embeddings once
(Tier 0/1) — training the DT then costs the same as today. Only Tier 2 pays the FM
forward/backward every step.

See the INTEGRATION block at the bottom for the exact call sites.
"""
import torch
import torch.nn as nn


# -----------------------------------------------------------------------------
#  1. Foundation-model wrapper (per-chunk encoder)
# -----------------------------------------------------------------------------
class ECGFMEncoder(nn.Module):
    """
    Wrap a pretrained ECG FM as a per-chunk feature extractor.
        input : (B, in_leads, L)   one 10s ECG chunk resampled to the FM's rate
        output: (B, fm_dim)        pooled chunk embedding
    """
    def __init__(self, backbone=None, fm_dim=768, in_leads=1, freeze=True):
        super().__init__()
        # backbone: any nn.Module mapping (B, in_leads, L) -> (B, fm_dim)
        #           or (B, T', fm_dim) token sequence (mean-pooled below).
        # Load the real FM via load_ecg_fm(); this fallback CNN lets the whole
        # pipeline run/test without the checkpoint.
        self.backbone = backbone if backbone is not None else _FallbackCNN(in_leads, fm_dim)
        self.fm_dim = fm_dim
        self.frozen = freeze
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()          # keep FM in eval() (no dropout/BN drift) even in train
        return self

    def forward(self, x):                 # x: (B, in_leads, L)
        ctx = torch.no_grad() if self.frozen else torch.enable_grad()
        with ctx:
            h = self.backbone(x)          # (B, fm_dim) or (B, T', fm_dim)
        if h.dim() == 3:
            h = h.mean(dim=1)             # (B, fm_dim)  mean-pool the token axis
        return h


def load_ecg_fm(checkpoint_path, fm_dim=1024, in_leads=1, freeze=True):
    """
    Load ECGFounder (NEJM AI 2025; Net1D CNN, 10s @ 500Hz input) as the chunk
    encoder. Use checkpoint/1_lead_ECGFounder.pth with in_leads=1 (the dedicated
    single-lead weights) or 12_lead_ECGFounder.pth with in_leads=12. The pooled
    deep-feature dimension is fixed by the architecture: fm_dim must be 1024.
    Swap this body for a different FM — the rest of the pipeline only needs an
    nn.Module: (B, in_leads, L) -> (B, fm_dim).
    """
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ecgfounder"))
    from net1d import Net1D

    if fm_dim != 1024:
        raise ValueError(f"ECGFounder deep features are 1024-dim, got fm_dim={fm_dim}")
    net = Net1D(                                     # ft_1lead_ECGFounder hyperparams
        in_channels=in_leads, base_filters=64, ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16, stride=2, groups_width=16,
        use_bn=False, use_do=False, n_classes=1, verbose=False)
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:                                # older torch / non-tensor payload
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    state = {k: v for k, v in state.items() if not k.startswith("dense.")}   # drop clf head
    missing, unexpected = net.load_state_dict(state, strict=False)
    bad = [k for k in missing if not k.startswith("dense.")] + list(unexpected)
    if bad:
        raise RuntimeError(f"ECGFounder checkpoint/architecture mismatch: {bad[:8]}")
    net.dense = nn.Identity()                        # forward -> pooled deep features (B, 1024)
    return ECGFMEncoder(backbone=net, fm_dim=fm_dim, in_leads=in_leads, freeze=freeze)


class _FallbackCNN(nn.Module):
    """Tiny 1-D CNN standing in for the FM so code runs without a checkpoint."""
    def __init__(self, in_leads, fm_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_leads, 64, 15, stride=4, padding=7), nn.GELU(),
            nn.Conv1d(64, 128, 11, stride=4, padding=5),      nn.GELU(),
            nn.Conv1d(128, fm_dim, 7, stride=2, padding=3),   nn.GELU(),
            nn.AdaptiveAvgPool1d(1),                          # (B, fm_dim, 1)
        )

    def forward(self, x):                 # (B, in_leads, L)
        return self.net(x).squeeze(-1)    # (B, fm_dim)


# -----------------------------------------------------------------------------
#  2. Chunk aggregator: n_chunks chunk embeddings -> one per-minute state
# -----------------------------------------------------------------------------
class ChunkAggregator(nn.Module):
    """
    Attention-pool n_chunks chunk embeddings into one minute-level vector.
        input : (..., n_chunks, fm_dim)
        output: (..., out_dim)
    A learnable query attends over the chunks, so the minute state is a
    data-dependent mix — the model can localize the 10s sub-window carrying the
    apnea signature instead of averaging it away.
    """
    def __init__(self, fm_dim, out_dim, n_heads=4):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, fm_dim) * 0.02)   # learnable CLS query
        self.attn = nn.MultiheadAttention(fm_dim, n_heads, batch_first=True)
        self.proj = nn.Linear(fm_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x):                                  # x: (..., n_chunks, fm_dim)
        lead = x.shape[:-2]                                # remember leading dims, e.g. (B, seq)
        x = x.reshape(-1, x.shape[-2], x.shape[-1])        # (N, n_chunks, fm_dim)
        q = self.q.expand(x.size(0), -1, -1)              # (N, 1, fm_dim)
        pooled, _ = self.attn(q, x, x)                     # (N, 1, fm_dim)
        out = self.ln(self.proj(pooled.squeeze(1)))        # (N, out_dim)
        return out.reshape(*lead, out.shape[-1])           # (B, seq, out_dim)


# -----------------------------------------------------------------------------
#  3a. Tier-1 embed_state: precomputed frozen embeddings + learned aggregator
# -----------------------------------------------------------------------------
class ChunkStateEmbed(nn.Module):
    """
    Drop-in replacement for DecisionTransformer.embed_state when states are
    PRECOMPUTED frozen FM embeddings.
        input : (B, seq, n_chunks, fm_dim)
        output: (B, seq, hidden_dim)
    """
    def __init__(self, fm_dim, hidden_dim, n_heads=4):
        super().__init__()
        self.agg = ChunkAggregator(fm_dim, hidden_dim, n_heads)

    def forward(self, states):            # (B, seq, n_chunks, fm_dim)
        return self.agg(states)           # (B, seq, hidden_dim)


# -----------------------------------------------------------------------------
#  3b. Tier-2 embed_state: fine-tune the FM end-to-end from raw ECG chunks
# -----------------------------------------------------------------------------
class FMStateEncoder(nn.Module):
    """
    Drop-in replacement for DecisionTransformer.embed_state when states are RAW
    resampled ECG chunks (enables fine-tuning the FM through the DT loss).
        input : (B, seq, n_chunks, L)     L = chunk_s * fm_fs
        output: (B, seq, hidden_dim)
    """
    def __init__(self, encoder: ECGFMEncoder, fm_dim, hidden_dim, n_heads=4):
        super().__init__()
        self.encoder = encoder
        self.agg = ChunkAggregator(fm_dim, hidden_dim, n_heads)

    def forward(self, states):            # (B, seq, n_chunks, L)
        B, S, C, L = states.shape
        x = states.reshape(B * S * C, 1, L)     # (B*S*C, 1, L)  one lead per chunk
        emb = self.encoder(x)                   # (B*S*C, fm_dim)
        emb = emb.reshape(B * S, C, -1)         # (B*S, n_chunks, fm_dim)
        return self.agg(emb).reshape(B, S, -1)  # (B, seq, hidden_dim)


# =============================================================================
#  INTEGRATION  (changes to the existing pipeline)
# =============================================================================
# Tier 0 (frozen, mean-pooled offline) — ZERO model/test changes:
#   * data prep: states = build_fm_states(minutes, fs, enc, pool="mean")  # (N, fm_dim)
#   * train.py / test.py: nothing — state_dim is picked up from the array (== fm_dim).
#
# Tier 1 (frozen precomputed + learned aggregator) — the recommended setting:
#   * data prep: states = build_fm_states(minutes, fs, enc, pool="none")  # (N, n_chunks, fm_dim)
#   * model.py forward(): change the unpack line
#         batch_size, seq_len, _ = states.shape        # OLD (3-D)
#         batch_size, seq_len = states.shape[:2]        # NEW (handles 4-D chunk states)
#   * after building the model:
#         from ecg_fm_encoder import ChunkStateEmbed
#         model.embed_state = ChunkStateEmbed(fm_dim, model.hidden_dim)
#         model.state_dim   = (n_chunks, fm_dim)        # so test.py sizes its history buffers
#   * test.py rollout buffers: states_hist = torch.zeros((1, ctx, n_chunks, fm_dim), ...)
#
# Tier 2 (fine-tune) — same as Tier 1 but:
#         enc = load_ecg_fm(ckpt, freeze=False)
#         model.embed_state = FMStateEncoder(enc, fm_dim, model.hidden_dim)
#     and states are raw resampled chunks (N, n_chunks, L); use a small LR (e.g. 1e-5)
#     on the encoder params (param group) to avoid catastrophic forgetting.
#
# NOTE: with FM embeddings you can DROP RobustScaler — embeddings are already
# learned, bounded representations; ChunkAggregator's LayerNorm handles scale.
