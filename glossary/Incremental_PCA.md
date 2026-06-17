# Incremental PCA

A variant of PCA that processes data in mini-batches rather than all at once, updating the principal components after each batch. Useful when the full dataset doesn't fit in memory, or when data arrives sequentially over time.

---

## Intuition

Standard PCA needs all data in memory simultaneously to compute the covariance matrix. Incremental PCA instead maintains a running approximation — each new batch nudges the principal components slightly. Given enough data, it converges to the same result as batch PCA.

Think of it as learning the "shape" of the data gradually, rather than needing to see the whole picture at once.

---

## How It Works

Incremental PCA uses a numerically stable algorithm (based on SVD of partial data) that can be updated batch by batch:

1. Process batch 1 → estimate initial principal components
2. Process batch 2 → update components to account for new data
3. Repeat until all data is seen (or indefinitely for streaming data)

The components converge toward the true batch PCA solution. The approximation quality improves with more data.

---

## Python Example

```python
from sklearn.decomposition import IncrementalPCA
import numpy as np
import joblib

ipca = IncrementalPCA(n_components=10, batch_size=256)

# Training on batches (e.g. reading from disk in chunks)
for batch in data_loader:          # each batch: (256, 89)
    ipca.partial_fit(batch)

# Apply projection
X_reduced = ipca.transform(X)      # same interface as regular PCA

# Save
joblib.dump(ipca, "ipca.pkl")

print(ipca.explained_variance_ratio_)
```

The key method is `partial_fit()` — call it once per batch, as many times as needed.

---

## Comparison to Standard PCA

| | Standard PCA | Incremental PCA |
|---|---|---|
| Memory | Requires full dataset in RAM | One batch at a time |
| Speed | Faster (single SVD) | Slower (many partial SVDs) |
| Result quality | Exact | Approximate (converges with more data) |
| Online use | No | Yes (call `partial_fit` on new data) |
| Frozen for inference | Yes | Yes (stop updating and freeze) |

---

## Online / Streaming Use

You can call `partial_fit()` indefinitely as new data arrives. However:

**The projection keeps shifting.** Each `partial_fit` call may rotate the axes slightly. A vector computed before an update is not directly comparable to one computed after — the same audio will produce a different output vector.

This is why Incremental PCA is **not suitable as the final inference projection** in this project. It's useful only during the **offline training phase** to build a projection from a large corpus that doesn't fit in RAM.

---

## With Exponential Forgetting (EMA-PCA)

Standard Incremental PCA weights all data equally — old batches count as much as new ones. An EMA (Exponential Moving Average) variant discounts old data:

```python
# Manual EMA covariance update
lam = 0.95   # forgetting factor: 1.0 = no forgetting, 0.0 = only latest batch

cov = None
mean = None

for batch in stream:
    batch_mean = batch.mean(axis=0)
    batch_cov  = np.cov(batch.T)

    if cov is None:
        cov, mean = batch_cov, batch_mean
    else:
        mean = lam * mean + (1 - lam) * batch_mean
        cov  = lam * cov  + (1 - lam) * batch_cov

# Recompute PCA from current cov
eigenvalues, eigenvectors = np.linalg.eigh(cov)
components = eigenvectors[:, -n_components:][:, ::-1].T
```

Higher `λ` = longer memory, slower adaptation. Lower `λ` = forgets old data faster, adapts to distribution shift more quickly.

This is useful for **offline corpus building**: stream audio through, maintain an EMA covariance, extract principal components at the end. Then freeze.

---

## In This Project

Incremental PCA was considered as a mechanism for adapting to unknown or changing audio sources. Ruled out for inference because the shifting projection violates the determinism constraint — the same timbre must always produce the same vector.

Valid uses in this project:
- **Fitting PCA on a large corpus** that doesn't fit in RAM — use `partial_fit` batch by batch, then freeze
- **EMA covariance during corpus analysis** — understanding how much the distribution shifts across different audio sources, to inform anchor selection
- **Offline exploration only** — never called at VST inference time

See [PCA.md](PCA.md) for the base concept and [Anchor_Based_Projection.md](Anchor_Based_Projection.md) for the chosen inference approach.
