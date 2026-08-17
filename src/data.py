"""
Modular addition dataset for the grokking reproduction.

We enumerate ALL p*p pairs (a, b), build the token sequence "a b =", and label
each with (a + b) mod p. Following Nanda et al., 30% of all pairs are used for
training (full-batch) and the remaining 70% are the held-out test set.
"""

import torch


def make_dataset(p: int = 113, train_frac: float = 0.3, seed: int = 0):
    """Return (train_x, train_y, test_x, test_y).

    x: (N, 3) long tokens [a, b, eq_token];  eq_token = p (the last vocab id).
    y: (N,)  long labels  (a + b) mod p.
    """
    eq_token = p
    a = torch.arange(p).repeat_interleave(p)   # (p*p,)
    b = torch.arange(p).repeat(p)              # (p*p,)
    eq = torch.full_like(a, eq_token)
    x = torch.stack([a, b, eq], dim=1)         # (p*p, 3)
    y = (a + b) % p                            # (p*p,)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(p * p, generator=g)
    n_train = int(train_frac * p * p)
    train_idx, test_idx = perm[:n_train], perm[n_train:]

    return x[train_idx], y[train_idx], x[test_idx], y[test_idx]


if __name__ == "__main__":
    tx, ty, vx, vy = make_dataset()
    print("train:", tx.shape, ty.shape, "| test:", vx.shape, vy.shape)
    print("example:", tx[0].tolist(), "->", ty[0].item(),
          "check:", (tx[0, 0].item() + tx[0, 1].item()) % 113)
