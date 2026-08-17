"""
Training loop for the grokking reproduction.

Matches Nanda et al. (2023):
  - full-batch gradient descent
  - AdamW, lr = 1e-3, weight_decay = 1.0
  - 40,000 epochs
  - loss/accuracy measured at the FINAL sequence position over the p classes

We log train/test loss and accuracy on a log-spaced schedule and save model
checkpoints at those same points so the later Fourier analysis can inspect the
weights across the memorization -> circuit-formation -> cleanup phases.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import GrokkingTransformer
from data import make_dataset


def loss_and_acc(model, x, y):
    logits = model(x)[:, -1, :model.p]        # final position, first p classes
    loss = F.cross_entropy(logits, y)
    acc = (logits.argmax(-1) == y).float().mean()
    return loss, acc


def log_spaced_steps(n_epochs, n_points=300):
    """Epoch indices roughly log-spaced (dense early, sparse late)."""
    pts = np.unique(np.round(np.logspace(0, np.log10(n_epochs - 1), n_points)))
    return set(int(p) for p in pts) | {0, n_epochs - 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=113)
    ap.add_argument("--epochs", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--train_frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", type=str, default=".")
    ap.add_argument("--ckpt_every_log", action="store_true", default=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(os.cpu_count() or 4)   # use all CPU cores for speed
    device = "cpu"

    tx, ty, vx, vy = make_dataset(args.p, args.train_frac, args.seed)
    tx, ty, vx, vy = [t.to(device) for t in (tx, ty, vx, vy)]

    model = GrokkingTransformer(p=args.p).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd,
                            betas=(0.9, 0.98))

    log_steps = log_spaced_steps(args.epochs)
    ckpt_dir = os.path.join(args.outdir, "checkpoints")
    log_dir = os.path.join(args.outdir, "logs")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    hist = {"epoch": [], "train_loss": [], "test_loss": [],
            "train_acc": [], "test_acc": []}

    print(f"params={n_params} | train={tuple(tx.shape)} test={tuple(vx.shape)} "
          f"| epochs={args.epochs} lr={args.lr} wd={args.wd}")
    t0 = time.time()

    for epoch in range(args.epochs):
        model.train()
        opt.zero_grad()
        tr_loss, tr_acc = loss_and_acc(model, tx, ty)
        tr_loss.backward()
        opt.step()

        if epoch in log_steps:
            model.eval()
            with torch.no_grad():
                te_loss, te_acc = loss_and_acc(model, vx, vy)
            hist["epoch"].append(epoch)
            hist["train_loss"].append(tr_loss.item())
            hist["test_loss"].append(te_loss.item())
            hist["train_acc"].append(tr_acc.item())
            hist["test_acc"].append(te_acc.item())

            torch.save({"epoch": epoch, "state_dict": model.state_dict()},
                       os.path.join(ckpt_dir, f"ckpt_{epoch:06d}.pt"))

            with open(os.path.join(log_dir, "history.json"), "w") as f:
                json.dump(hist, f)

            el = time.time() - t0
            print(f"epoch {epoch:6d} | train_acc {tr_acc:.3f} test_acc {te_acc:.3f} "
                  f"| train_loss {tr_loss:.4f} test_loss {te_loss:.4f} | {el:6.1f}s")

    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
