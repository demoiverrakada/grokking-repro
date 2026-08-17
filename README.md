# Reproducing "Progress Measures for Grokking via Mechanistic Interpretability"

A from-scratch reproduction of **Nanda, Chan, Lieberum, Smith & Steinhardt
(2023)**, *Progress Measures for Grokking via Mechanistic Interpretability*
([arXiv:2301.05217](https://arxiv.org/abs/2301.05217)).

The transformer, training loop, Fourier analysis, and progress measures are all
implemented by hand in PyTorch — Nanda's public Colab was used only as a
correctness reference, not copied.

## The result being reproduced

A 1-layer transformer trained on `(a + b) mod 113` first **memorizes** (train
accuracy → 100 %, test ≈ chance), then thousands of epochs later **suddenly
generalizes** ("grokking"). The paper shows the network learns a real
algorithm — mapping numbers onto a circle via **discrete Fourier features** and
doing addition as **rotation** — and defines continuous *progress measures*
proving the "sudden" jump is the gradual amplification of a structured circuit
followed by cleanup of the memorized components.

## Setup (matches the paper)

| | |
|---|---|
| Task | `(a + b) mod p`, `p = 113` |
| Model | 1 layer, `d_model=128`, 4 heads, `d_mlp=512`, ReLU, **no LayerNorm**, untied embed/unembed |
| Optimizer | AdamW, `lr=1e-3`, `weight_decay=1.0`, full-batch |
| Data | 30 % of all 113×113 pairs for training |
| Training | 40,000 epochs |

## Layout

```
src/model.py      1-layer transformer (hand-rolled attention + MLP)
src/data.py       modular-addition dataset, 30% train split
src/train.py      full-batch training loop, log-spaced checkpoints + history
src/plots.py      Level 1: the grokking curve
src/analysis.py   Level 2: Fourier spectrum, key frequencies, progress measures
figures/          output plots
checkpoints/      log-spaced model snapshots across training
logs/             history.json, progress_measures.json
```

## Run

```bash
# 1. train (writes checkpoints + logs/history.json)
.venv/bin/python src/train.py --epochs 40000 --seed 0 --outdir .

# 2. Level 1 — grokking curve
.venv/bin/python src/plots.py

# 3. Level 2 — single checkpoint (embedding Fourier spectrum + measures)
.venv/bin/python src/analysis.py single

# 4. Level 2 — progress measures across the whole run
.venv/bin/python src/analysis.py sweep
```

## Progress measures implemented

- **Restricted loss** — keep only the constant + the 4 product terms per key
  frequency in the 2D Fourier decomposition of the logits; loss over all inputs.
  Tracks the *generalizing* circuit.
- **Excluded loss** — zero those same directions, keep the rest; loss on
  *training* data. Tracks the *memorizing* solution.
- **Gini coefficient** — sparsity of the embedding's Fourier spectrum.

## Status / notes

- Trained on CPU (single space, 4 cores). The model is tiny (~226 K params); a
  full 40 K-epoch run takes ~1.5–2 h.
- Key frequencies are **seed-dependent** — this run's frequencies will differ
  from the paper's `{14,35,41,42,52}`; that is expected, not a bug.
