# UMAP — Uniform Manifold Approximation and Projection

A non-linear dimensionality reduction method that preserves local neighborhood structure — nearby points in the original space stay nearby in the reduced space. Much better than PCA at revealing clusters, manifolds, and non-linear patterns in high-dimensional data.

---

## Intuition

PCA finds the global "flattest" directions in data. UMAP instead asks: "for each point, who are its nearest neighbors?" and tries to build a low-dimensional layout where those neighborhood relationships are preserved.

Think of it as trying to unfold a crumpled piece of paper — flattening it so that points that were close on the paper's surface stay close, even though a purely global projection (PCA) might scatter them.

The result is often dramatically more interpretable: clusters of similar sounds appear as visible islands, gradients of changing timbre appear as smooth curves.

---

## UMAP vs PCA

| | PCA | UMAP |
|---|---|---|
| Type | Linear | Non-linear |
| Preserves | Global variance | Local neighborhoods |
| Reveals clusters | Poorly | Well |
| Speed | Very fast | Moderate (minutes on large datasets) |
| Deterministic | Yes | Mostly (with fixed random seed) |
| Generalizes to new points | Yes (fixed projection matrix) | Only with parametric variant |
| Interpretable axes | Somewhat | No — axes are arbitrary |

---

## The Generalization Problem

Standard UMAP (`umap-learn`) fits a projection to training data but **cannot map new unseen points** to the same space — you'd have to refit including the new point, which rotates the entire embedding. This makes it unsuitable for inference.

**Parametric UMAP** trains a neural network encoder alongside the UMAP objective. The encoder generalizes to new points and always produces consistent output. This is the version relevant for production use.

---

## Python Example (Standard UMAP — for visualization only)

```python
import umap
import numpy as np

reducer = umap.UMAP(n_components=2, random_state=42)
embedding = reducer.fit_transform(X_train)  # (n_samples, 2) — for plotting

# Cannot reliably call reducer.transform(new_point) — axes may not be consistent
```

## Python Example (Parametric UMAP — for inference)

```python
from umap.parametric_umap import ParametricUMAP
import numpy as np

reducer = ParametricUMAP(n_components=8)
reducer.fit(X_train)

# Now generalizes to new points
new_embedding = reducer.transform(new_sample)  # consistent output

# Save encoder
reducer.encoder.save("umap_encoder")
```

Parametric UMAP requires TensorFlow. The encoder is a small neural network — portable to C++ via ONNX if needed, but more complex than a float matrix.

---

## When to Use UMAP in This Project

**Exploration only (standard UMAP):** visualize the feature space — do similar sounds cluster together? Do different instrument families separate? This tells you whether your feature vector is capturing meaningful structure before committing to an anchor-based projection.

**Not recommended for the final projection** — either the axes are unstable (standard) or requires a neural network at inference (parametric), violating the C++ portability constraint.

Use UMAP plots as a diagnostic: if the 89-dim feature space shows no structure in UMAP, the features are not capturing the variation you care about and need to be revised.

---

## Reading a UMAP Plot

- **Tight clusters** = those sounds are very similar in your feature space
- **Gradients** = smooth variation along some axis (e.g. brightness, density)
- **Isolated points** = outliers or unusual sounds
- **Overlapping groups** = your features can't distinguish those categories

The absolute positions and axis directions are meaningless — only distances and neighborhoods matter.
