# Anchor-Based Projection

A method for mapping audio (or any high-dimensional input) to a fixed-size vector by measuring similarity to a set of pre-chosen reference examples called anchors. Each output dimension answers: "how similar is this input to anchor N?"

---

## Intuition

Instead of learning abstract axes (like PCA does), you pick a set of real, concrete reference sounds — a pure sine wave, a snare drum hit, a breathy vowel, white noise, etc. For any new input, you compute how similar it is to each reference. The result is a vector like `[0.9, 0.1, 0.4, 0.05, ...]` meaning "sounds very much like anchor 1, nothing like anchor 2, somewhat like anchor 3..."

The space is no longer abstract — every dimension has a direct interpretation.

---

## How It Works

### 1. Choose anchors
Select or cluster a set of representative sounds from your data (or hand-pick them). Each anchor is stored as a feature vector (e.g. MFCC + mel + chroma, 89 dims), not as raw audio.

### 2. Set bandwidths
For each anchor, compute σ (sensitivity) — typically the median distance to its k nearest neighbors among all training samples. Small σ = sensitive to fine differences near this anchor.

### 3. At inference, compute RBF similarity to each anchor
```
output_i = exp( -||features(x) - anchor_i||² / (2σ_i²) )
```
Stack all outputs → your output vector. See [RBF.md](RBF.md) for the full explanation.

### 4. Export
Save `anchors.npy` (shape: `n_anchors × n_features`) and `sigmas.npy` (shape: `n_anchors`). These two float arrays are the entire "model."

---

## Python Example

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

# --- Offline: build anchors from training data ---

# X_train: (n_samples, n_features) — feature vectors from a corpus of audio
k_anchors = 32

# Option A: k-means cluster centers as anchors
km = KMeans(n_clusters=k_anchors, random_state=0).fit(X_train)
anchors = km.cluster_centers_          # (32, n_features)

# Compute per-anchor sigma = median distance to k nearest neighbors
k_nn = 10
nbrs = NearestNeighbors(n_neighbors=k_nn + 1).fit(X_train)
sigmas = []
for anchor in anchors:
    dists, _ = nbrs.kneighbors([anchor])
    sigmas.append(np.median(dists[0][1:]))  # exclude self
sigmas = np.array(sigmas)

np.save("anchors.npy", anchors)
np.save("sigmas.npy", sigmas)

# --- Inference: apply to new audio ---

def project(features, anchors, sigmas):
    diffs = anchors - features
    sq_dist = np.sum(diffs ** 2, axis=1)
    return np.exp(-sq_dist / (2 * sigmas ** 2))

features = extract_features(new_audio)   # (n_features,)
vector = project(features, anchors, sigmas)  # (32,) — output vector
```

---

## Choosing Anchors

**K-means centers** — data-driven, covers the distribution automatically. Good default.

**Hand-picked sounds** — explicitly interpretable. E.g. "anchor 0 = pure sine, anchor 1 = white noise, anchor 2 = kick drum..." Useful when you want the output dimensions to mean something specific.

**Random samples from data** — simpler than k-means, often works nearly as well.

More anchors = higher output dimensionality = finer discrimination, but more compute. 16–64 is a reasonable starting range to explore.

---

## Properties

| Property | Detail |
|---|---|
| Deterministic | Yes — frozen anchors + sigmas, same input always produces same output |
| Interpretable | Yes — each dimension = similarity to a named/known sound |
| Handles non-linearity | Yes — via per-anchor σ, see [RBF.md](RBF.md) |
| C++ portable | Yes — two float arrays + a loop, no ML runtime |
| Extensible | Add anchors → add output dimensions, old dimensions unchanged |
| Needs training data | Only for anchor selection and σ estimation; can also use hand-picked anchors |

---

## Limitations

- **Coverage** — if no anchor is near a region of feature space, inputs there map to near-zero on all dimensions and are indistinguishable from each other. Requires anchors that cover the full expected input distribution.
- **Anchor quality matters** — bad or redundant anchors waste output dimensions.
- **Fixed after deployment** — adding anchors changes vector dimensionality, breaking compatibility with stored vectors. Plan dimensionality carefully before deploying.

---

## In This Project

Chosen as the primary candidate approach for the VST plugin because it satisfies all hard constraints: deterministic, C++-portable, no ML runtime, linear algebra only. During the Python exploration phase: experiment with different anchor sets, dimensionalities, and σ strategies, then evaluate using the metrics in [CLAUDE.md](../CLAUDE.md).
