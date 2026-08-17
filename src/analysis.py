"""
Mechanistic-interpretability analysis for the grokking reproduction
(Level 2), following Nanda et al. (2023).

Provides:
  1. A 1D Fourier basis over the p number-tokens, used to show the learned
     embedding W_E is SPARSE in the Fourier domain (only a few key frequencies).
  2. Identification of the model's "key frequencies".
  3. The three progress measures:
       - restricted loss : keep ONLY the constant + the 4 product terms per key
                           frequency in the 2D Fourier decomposition of the
                           logits; measure loss over all inputs. Tracks the
                           GENERALIZING circuit.
       - excluded loss   : ZERO those same directions, keep the rest; measure on
                           TRAIN data. Tracks the MEMORIZING solution.
       - gini            : Gini coefficient of the Fourier-component norms of
                           W_E (sparsity of the embedding in Fourier space).

Run modes:
  python src/analysis.py single   [--ckpt path]   # analyse one checkpoint
  python src/analysis.py sweep                     # progress measures vs epoch
"""

import argparse
import glob
import json
import os
import re

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import GrokkingTransformer
from data import make_dataset


# ----------------------------------------------------------------------------
# Fourier basis over Z_p
# ----------------------------------------------------------------------------
def fourier_basis(p: int):
    """Orthonormal 1D Fourier basis of R^p.

    Returns (F, names) where F is (p, p): row 0 is the constant, then for each
    frequency k=1..(p-1)/2 a cos row (index 2k-1) and a sin row (index 2k).
    """
    x = torch.arange(p).float()
    rows = [torch.ones(p)]
    names = ["const"]
    for k in range(1, p // 2 + 1):
        w = 2 * np.pi * k / p
        rows.append(torch.cos(w * x))
        rows.append(torch.sin(w * x))
        names += [f"cos{k}", f"sin{k}"]
    F_ = torch.stack(rows, dim=0)
    F_ = F_ / F_.norm(dim=1, keepdim=True)   # orthonormalise
    return F_, names


def freq_of_index(i):
    """Fourier-row index -> frequency k (0 for the constant row)."""
    return 0 if i == 0 else (i + 1) // 2


# ----------------------------------------------------------------------------
# Load model
# ----------------------------------------------------------------------------
def load_model(ckpt_path, p=113):
    model = GrokkingTransformer(p=p)
    sd = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(sd["state_dict"])
    model.eval()
    return model, sd["epoch"]


def all_logits(model):
    """Logits over the p output classes for EVERY (a, b) pair -> (p, p, p)."""
    p = model.p
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    eq = torch.full_like(a, p)
    x = torch.stack([a, b, eq], dim=1)
    with torch.no_grad():
        logits = model(x)[:, -1, :p]          # (p*p, p)
    return logits.reshape(p, p, p)


# ----------------------------------------------------------------------------
# Embedding Fourier spectrum + key frequencies
# ----------------------------------------------------------------------------
def embedding_fourier_norms(model):
    """Norm of each Fourier frequency in the number-token embedding W_E[:p]."""
    p = model.p
    Fb, names = fourier_basis(p)
    W = model.W_E.detach()[:p]                # (p, d_model)
    coeffs = Fb @ W                           # (p, d_model) in Fourier basis
    comp_norm = coeffs.norm(dim=1)            # per Fourier row
    # collapse cos/sin of the same frequency into one norm
    n_freq = p // 2
    freq_norm = torch.zeros(n_freq + 1)
    freq_norm[0] = comp_norm[0]
    for k in range(1, n_freq + 1):
        freq_norm[k] = (comp_norm[2 * k - 1] ** 2 + comp_norm[2 * k] ** 2).sqrt()
    return freq_norm, comp_norm


def key_frequencies(model, n=5):
    freq_norm, _ = embedding_fourier_norms(model)
    # ignore the constant (index 0); pick top-n frequencies by norm
    order = torch.argsort(freq_norm[1:], descending=True) + 1
    return sorted(int(k) for k in order[:n])


# ----------------------------------------------------------------------------
# Progress measures
# ----------------------------------------------------------------------------
def _key_mask(p, key_freqs):
    """(p, p) boolean mask over 2D Fourier indices for the KEPT directions:
    the (const,const) term plus, per key frequency k, the 4 products of
    {cos_k, sin_k} in a and b."""
    mask = torch.zeros(p, p, dtype=torch.bool)
    mask[0, 0] = True
    for k in key_freqs:
        idx = [2 * k - 1, 2 * k]              # cos_k, sin_k rows
        for i in idx:
            for j in idx:
                mask[i, j] = True
    return mask


def restricted_and_excluded_loss(model, key_freqs, train_x, train_y):
    """Return (restricted_loss, excluded_loss).

    restricted: keep ONLY key directions, evaluate on ALL inputs.
    excluded:   zero key directions, keep rest, evaluate on TRAIN inputs.
    """
    p = model.p
    Fb, _ = fourier_basis(p)
    logits = all_logits(model)                       # (p, p, p)

    # 2D forward transform over the (a, b) axes: Lf[i,j,v]
    Lf = torch.einsum("ia,jb,abv->ijv", Fb, Fb, logits)

    mask = _key_mask(p, key_freqs)                   # (p, p)

    # restricted: keep masked directions only
    Lf_restr = Lf * mask[:, :, None]
    logits_restr = torch.einsum("ia,jb,ijv->abv", Fb, Fb, Lf_restr)  # inverse

    # excluded: keep complement
    Lf_excl = Lf * (~mask)[:, :, None]
    logits_excl = torch.einsum("ia,jb,ijv->abv", Fb, Fb, Lf_excl)

    # labels for all pairs
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    y_all = ((a + b) % p)

    restr_flat = logits_restr.reshape(p * p, p)
    restricted_loss = F.cross_entropy(restr_flat, y_all).item()

    # excluded loss measured on the TRAINING inputs only
    a_tr, b_tr = train_x[:, 0], train_x[:, 1]
    excl_train = logits_excl[a_tr, b_tr]             # (n_train, p)
    excluded_loss = F.cross_entropy(excl_train, train_y).item()

    return restricted_loss, excluded_loss


def gini(x):
    """Gini coefficient of a non-negative vector (0 = uniform, 1 = sparse)."""
    x = torch.sort(x)[0]
    n = x.numel()
    idx = torch.arange(1, n + 1).float()
    return ((2 * idx - n - 1) * x).sum().item() / (n * x.sum().item() + 1e-12)


def embedding_gini(model):
    freq_norm, _ = embedding_fourier_norms(model)
    return gini(freq_norm)


# ----------------------------------------------------------------------------
# Runners
# ----------------------------------------------------------------------------
def run_single(ckpt_path):
    model, epoch = load_model(ckpt_path)
    tx, ty, _, _ = make_dataset(model.p)
    kf = key_frequencies(model)
    freq_norm, _ = embedding_fourier_norms(model)
    rl, el = restricted_and_excluded_loss(model, kf, tx, ty)
    g = embedding_gini(model)
    print(f"checkpoint epoch {epoch}")
    print(f"  key frequencies : {kf}")
    print(f"  restricted loss : {rl:.4f}")
    print(f"  excluded loss   : {el:.4f}")
    print(f"  embedding gini  : {g:.4f}")

    # plot embedding Fourier spectrum
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(range(len(freq_norm)), freq_norm.numpy())
    ax.set_xlabel("frequency k")
    ax.set_ylabel("‖Fourier component‖ of W_E")
    ax.set_title(f"Embedding is sparse in Fourier space (epoch {epoch}); "
                 f"key freqs={kf}")
    fig.tight_layout()
    out = f"figures/embedding_fourier_epoch{epoch:06d}.png"
    fig.savefig(out, dpi=130)
    print("  saved", out)


def run_sweep():
    ckpts = sorted(glob.glob("checkpoints/ckpt_*.pt"))
    if not ckpts:
        print("no checkpoints found")
        return
    # key frequencies fixed from the FINAL (converged) model for a stable basis
    final_model, _ = load_model(ckpts[-1])
    kf = key_frequencies(final_model)
    print("key frequencies (from final model):", kf)

    tx, ty, _, _ = make_dataset(final_model.p)
    rows = {"epoch": [], "restricted": [], "excluded": [], "gini": []}
    for c in ckpts:
        m, ep = load_model(c)
        rl, el = restricted_and_excluded_loss(m, kf, tx, ty)
        g = embedding_gini(m)
        rows["epoch"].append(ep)
        rows["restricted"].append(rl)
        rows["excluded"].append(el)
        rows["gini"].append(g)
        print(f"epoch {ep:6d} | restricted {rl:7.4f} | excluded {el:7.4f} | gini {g:.4f}")

    with open("logs/progress_measures.json", "w") as f:
        json.dump({"key_freqs": kf, **rows}, f)

    # plot the three progress measures against epoch
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(rows["epoch"], rows["restricted"], label="restricted loss (generalizing circuit)", lw=2)
    ax.plot(rows["epoch"], rows["excluded"], label="excluded loss (memorization)", lw=2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("epoch (log)"); ax.set_ylabel("loss (log)")
    ax2 = ax.twinx()
    ax2.plot(rows["epoch"], rows["gini"], "k--", alpha=0.6, label="embedding Gini (sparsity)")
    ax2.set_ylabel("Gini coefficient")
    ax.set_title("Progress measures across training (key freqs=%s)" % kf)
    ax.legend(loc="center left"); ax2.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/progress_measures.png", dpi=130)
    print("saved figures/progress_measures.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["single", "sweep"])
    ap.add_argument("--ckpt", type=str, default=None)
    args = ap.parse_args()

    if args.mode == "single":
        ckpt = args.ckpt or sorted(glob.glob("checkpoints/ckpt_*.pt"))[-1]
        run_single(ckpt)
    else:
        run_sweep()
