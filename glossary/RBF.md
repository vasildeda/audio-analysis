# RBF — Radial Basis Function

A function that produces an output based on the distance between an input and a fixed reference point (called a center or anchor). In machine learning, RBF kernels are used to measure similarity in a way that handles non-linearity — unlike dot products, they respond to how close something is, not which direction it points.

---

## Intuition

Imagine placing a bell-shaped mound at a reference point in feature space. Points close to that reference score high; points far away score near zero. The width of the bell controls how quickly the score drops off with distance.

If you place multiple such bells at different reference points and record the score at each, you get a vector that describes "which bells does this input ring, and how strongly." This is the core idea behind anchor-based projection — see [Anchor-Based Projection](Anchor_Based_Projection.md).

---

## The Formula

The Gaussian RBF (most common form):

```
φ(x, c) = exp( -||x - c||² / (2σ²) )
```

- `x` — input vector
- `c` — center (reference/anchor) vector
- `||x - c||` — Euclidean distance between them
- `σ` (sigma) — bandwidth, controls the width of the bell
- Output is in `[0, 1]`: 1 when x = c, approaching 0 as distance grows

---

## The Role of Sigma (σ)

Sigma is the most important parameter:

| Small σ | Large σ |
|---|---|
| Narrow bell — only very close inputs score high | Wide bell — inputs far away still score moderately |
| Sensitive to fine local differences | Coarse, sees broad regions |
| Good for dense regions of feature space | Good for sparse regions |

Setting σ per-anchor (rather than globally) lets you adapt to local density:
- Anchors in perceptually rich, densely populated regions → small σ (high sensitivity)
- Anchors in sparse regions → large σ (broader reach)

A common heuristic: set `σ` to the median distance from the anchor to its k nearest neighbors in the training data.

---

## Python Example

```python
import numpy as np

def rbf(x, centers, sigmas):
    """
    x: (n_features,) input vector
    centers: (n_anchors, n_features) anchor matrix
    sigmas: (n_anchors,) per-anchor bandwidths
    returns: (n_anchors,) similarity vector
    """
    diffs = centers - x                          # (n_anchors, n_features)
    sq_distances = np.sum(diffs ** 2, axis=1)    # (n_anchors,)
    return np.exp(-sq_distances / (2 * sigmas ** 2))

# Example
centers = np.load("anchors.npy")   # (32, 89) — 32 anchors in 89-dim feature space
sigmas  = np.load("sigmas.npy")    # (32,)
x       = extract_features(audio)  # (89,)

vector = rbf(x, centers, sigmas)   # (32,) — the output vector
```

In C++ this is a loop over anchors: subtract, square-sum, exponentiate. No ML library needed.

---

## Why Not Just Use Euclidean Distance?

Raw distance has two problems:

1. **Unbounded** — the range depends on the scale of features, making vectors hard to compare or store consistently. RBF maps everything to `[0, 1]`.
2. **Linear** — equal distance steps produce equal output steps, even if the perceptual importance varies. RBF's exponential drop-off means proximity is emphasized: being very close matters a lot more than being moderately close.

---

## Limitations

- Output is always positive and bounded — you lose sign information. This is usually fine for similarity/retrieval but worth noting.
- Sensitive to feature scaling — normalize inputs before computing distances, otherwise high-variance dimensions dominate `||x - c||`.
- Anchor placement matters — if anchors don't cover a region of the feature space, that region maps to near-zero on all dimensions (invisible to retrieval). Good anchor selection is important.

---

## In This Project

Used as the core of the anchor-based projection. Each output dimension = RBF similarity to one anchor sound. Per-anchor σ handles non-linearity: regions of feature space with fine-grained perceptual variation get small σ, amplifying small differences that a linear projection (PCA) would discard. The entire computation exports to C++ as two float matrices (anchors + sigmas) with no ML runtime dependency.
