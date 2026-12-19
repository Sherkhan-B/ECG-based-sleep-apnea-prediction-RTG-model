"""
chunking.py — split each sampled 60s minute-window into 6 x 10s chunks and turn
them into Decision-Transformer states via an ECG foundation model.

Why 10s: it matches the native input length ECG-FM was pretrained on, so every
chunk is in-distribution for the encoder, and one 60s minute yields exactly 6
chunk tokens. This module replaces the handcrafted feature block (HRV + morph +
spectral) inside data_prep.process_single_patient's minute loop: wherever it
currently builds `hrv_dict`, instead call encode_minute(...) on the same
`cleaned_ecg[start_idx:end_idx]` window.
"""
import numpy as np
import torch
from scipy.signal import resample_poly


def split_into_chunks(ecg_minute: np.ndarray, fs: int,
                      n_chunks: int = 6, chunk_s: int = 10) -> np.ndarray:
    """
    ecg_minute : (L,) cleaned single-lead ECG for one sampled window (L ~ 55-60s * fs)
    returns    : (n_chunks, chunk_len)  float32, chunk_len = chunk_s * fs
                 last chunk is zero-padded / clipped so all chunks are equal length.
    """
    chunk_len = int(chunk_s * fs)
    out = np.zeros((n_chunks, chunk_len), dtype=np.float32)   # (n_chunks, chunk_len)
    for k in range(n_chunks):
        seg = ecg_minute[k * chunk_len:(k + 1) * chunk_len]   # (<=chunk_len,)
        out[k, :len(seg)] = seg
    return out


def resample_chunks(chunks: np.ndarray, fs_in: int, fs_out: int = 500) -> np.ndarray:
    """
    (n_chunks, L_in) @ fs_in  ->  (n_chunks, L_out) @ fs_out.
    ECG-FM expects 500 Hz; Apnea-ECG DB is 100 Hz  ->  up=5, down=1.
    """
    if fs_in == fs_out:
        return chunks.astype(np.float32)
    return resample_poly(chunks, fs_out, fs_in, axis=1).astype(np.float32)   # (n_chunks, L_out)


@torch.no_grad()
def encode_minute(ecg_minute, fs, encoder, fm_fs=500, in_leads=1,
                  pool="none", device="cpu"):
    """
    One minute of raw ECG -> chunk embeddings for the DT state.
        pool="none" -> (n_chunks, fm_dim)   (Tier 1: learned aggregator downstream)
        pool="mean" -> (fm_dim,)            (Tier 0: DT unchanged, state_dim = fm_dim)
    """
    chunks = split_into_chunks(ecg_minute, fs)               # (n_chunks, chunk_len@fs)
    chunks = resample_chunks(chunks, fs, fm_fs)              # (n_chunks, L@fm_fs)
    x = torch.from_numpy(chunks).unsqueeze(1).to(device)     # (n_chunks, 1, L)  1 lead
    if in_leads > 1:                                          # 12-lead FM: broadcast single lead
        x = x.repeat(1, in_leads, 1)                          # (n_chunks, in_leads, L)
    emb = encoder(x)                                          # (n_chunks, fm_dim)
    if pool == "mean":
        emb = emb.mean(dim=0)                                 # (fm_dim,)
    return emb.cpu().numpy()


def build_fm_states(minute_iter, fs, encoder, pool="none", **kw):
    """
    Offline precompute loop. `minute_iter` yields raw single-lead ECG per minute
    (drop-in where data_prep currently computes hrv_dict). Returns the states
    array to save into processed_*_dataset.npz in place of handcrafted features:
        pool="none" -> (N, n_chunks, fm_dim)
        pool="mean" -> (N, fm_dim)
    """
    states = [encode_minute(m, fs, encoder, pool=pool, **kw) for m in minute_iter]
    return np.stack(states, axis=0)                          # (N, ...)
