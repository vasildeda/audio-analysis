# PCA — Principal Component Analysis

A linear method that finds the directions of maximum variance in a dataset and projects data onto a smaller number of those directions, reducing dimensionality while retaining as much information as possible.

---

## Intuition

Imagine you have a cloud of points in 3D space that happen to form a flat pancake tilted at an angle. PCA finds the orientation of that pancake and gives you a new coordinate system aligned with it — so you can describe every point with just two numbers (position within the pancake) instead of three, losing almost nothing.

More generally: if your data has 89 dimensions but most of the interesting variation happens along 10 directions, PCA finds those 10 directions and lets you discard the rest.

The key word is **variance**. PCA finds directions where the data spreads out the most. Directions with little spread are treated as noise or redundancy and discarded.

---

## How It Works (Step by Step)

### 1. Center the data
Subtract the mean from every dimension so the data is centered at the origin. This is required — PCA measures variance around zero.

### 2. Compute the covariance matrix
For N-dimensional data, the covariance matrix is N×N. Entry `[i,j]` tells you how much dimensions i and j vary together. The diagonal is just the variance of each dimension.

### 3. Find eigenvectors and eigenvalues
The eigenvectors of the covariance matrix are the **principal components** — the directions of maximum variance. The corresponding eigenvalues tell you how much variance each direction captures.

The eigenvector with the largest eigenvalue = direction of most variance (1st principal component). Second largest = direction of second most variance, orthogonal to the first. And so on.

### 4. Project
Multiply your data by the matrix of selected eigenvectors. Each point is now expressed as coordinates along the principal components instead of the original dimensions.

---

## Key Terms

**Principal component** — one of the new axes found by PCA. A linear combination of the original dimensions.

**Explained variance** — the fraction of total variance captured by a given number of components. If the first 10 components explain 95% of variance, you can drop the rest with little loss.

**Loading** — how much each original dimension contributes to a principal component.

---

## Python Example

```python
import numpy as np
from sklearn.decomposition import PCA
import joblib

# X: array of shape (n_samples, n_features)
pca = PCA(n_components=10)
pca.fit(X_train)                          # learn the projection
X_reduced = pca.transform(X_train)        # apply it — shape: (n_samples, 10)

print(pca.explained_variance_ratio_)      # how much variance each component captures
print(pca.explained_variance_ratio_.sum()) # total retained variance

# Save for later use
joblib.dump(pca, "pca.pkl")

# Load and apply to new data
pca = joblib.load("pca.pkl")
new_reduced = pca.transform(new_sample)   # same projection, deterministic
```

---

## When to Use PCA

- Your features are high-dimensional and likely redundant (e.g. mel-spectrogram frames)
- You need a fast, deterministic, linear projection
- Data distribution is roughly Gaussian or at least unimodal
- You want an interpretable "how much variance is retained" answer

## Limitations

- **Linear only** — can't capture curved manifolds or clusters in non-obvious positions. Two clusters separated along a diagonal PCA might miss entirely if that direction has low global variance.
- **Global** — one projection for the entire dataset. Regions with locally important fine-grained variation (high density in a small volume) get compressed away because they contribute little to global variance. See [RBF.md](RBF.md) for a way around this.
- **Projection shifts on refit** — if you refit PCA on new data, the axes rotate. A vector computed before the refit is no longer comparable to one computed after. The projection must be frozen at inference time.
- **Sensitive to scale** — dimensions with large numeric ranges dominate. Normalize features before fitting.

---

## In This Project

PCA was considered for reducing the feature vector (MFCC + mel + chroma = 89 dims) to a smaller space. Ruled out as the final approach because:
- The projection must be frozen (fine, PCA supports this)
- But linear projection loses locally important timbral variation in dense regions of the feature space
- The anchor-based RBF approach handles both issues and is simpler to port to C++

PCA is still useful during **exploration** to visualize structure in the feature space before committing to an approach.
