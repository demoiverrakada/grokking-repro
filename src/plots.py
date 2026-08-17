"""Plot the grokking curve (Level 1 result) from logs/history.json."""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_grokking(history_path="logs/history.json", outpath="figures/grokking_curve.png"):
    with open(history_path) as f:
        h = json.load(f)

    ep = h["epoch"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(ep, h["train_acc"], label="train", lw=2)
    ax1.plot(ep, h["test_acc"], label="test", lw=2)
    ax1.set_xscale("log")
    ax1.set_xlabel("epoch (log)")
    ax1.set_ylabel("accuracy")
    ax1.set_title("Accuracy — memorize early, generalize late (grokking)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(ep, h["train_loss"], label="train", lw=2)
    ax2.plot(ep, h["test_loss"], label="test", lw=2)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("epoch (log)")
    ax2.set_ylabel("loss (log)")
    ax2.set_title("Loss")
    ax2.legend()
    ax2.grid(alpha=0.3)

    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.tight_layout()
    fig.savefig(outpath, dpi=130)
    print("saved", outpath)

    # Report the grokking gap: first epoch train_acc>0.99 vs first test_acc>0.9
    def first_ge(vals, thr):
        for e, v in zip(ep, vals):
            if v >= thr:
                return e
        return None
    print("train_acc>=0.99 at epoch:", first_ge(h["train_acc"], 0.99))
    print("test_acc>=0.90 at epoch: ", first_ge(h["test_acc"], 0.90))


if __name__ == "__main__":
    plot_grokking()
