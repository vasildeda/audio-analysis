# SOM — Self-Organising Map (Kohonen Map)

A neural network that maps high-dimensional input data onto a lower-dimensional grid of neurons while preserving the topology of the input space — nearby inputs activate nearby neurons. Used for dimensionality reduction, clustering, and visualization without labeled data.

---

## Intuition

Imagine stretching a net over a cloud of points in high-dimensional space. The net deforms to follow the shape of the data — dense regions pull more of the net toward them, sparse regions get less coverage. After training, each point in the data can be described by its position on the net.

Unlike PCA, which finds global linear directions, SOM captures non-linear structure. Unlike k-means, it preserves neighborhood relationships — two nearby clusters in the input space will land on nearby parts of the net, not arbitrary positions.

---

## How It Works

### Setup
A grid of neurons is defined in a low-dimensional output space (e.g. 5×5 = 25 neurons in 2D, or 5×5×5 = 125 neurons in 3D). Each neuron holds a weight vector of the same dimensionality as the input.

### Training (competitive learning)
For each training sample:
1. **Find the winner** — the neuron whose weight vector is closest to the input (Best Matching Unit, BMU)
2. **Update the winner and its neighbors** — pull them toward the input. Neurons closer to the BMU move more; neurons far away move less (neighborhood function)
3. **Decay** — over training, both the learning rate (α) and neighborhood radius (σ) shrink. Early training: coarse global organization. Late training: fine local tuning.

After training, the weight vectors reflect the distribution of the training data.

### Inference
For a new input, find the BMU — its position in the output grid is the output.

---

## Key Parameters

**Grid topology** — 2D grids are common for visualization; 3D or higher for use as an actual output vector. Higher-dimensional output grids preserve more information but require more neurons.

**Neighborhood function** — usually Gaussian: neurons at distance d from the BMU move by `exp(-d²/2σ²)`. σ starts large (global moves) and decays to near-zero (local fine-tuning).

**Learning rate α** — scales how much neurons move per step. Decays exponentially during training.

**Number of epochs** — more training = better organization, but diminishing returns. Too little training → poor topology; too much → over-fitting to training set.

---

## Python Example

```python
from minisom import MiniSom   # pip install minisom
import numpy as np

# X: (n_samples, n_features)
som = MiniSom(x=5, y=5, input_len=X.shape[1],
              sigma=1.0, learning_rate=0.5, random_seed=42)
som.random_weights_init(X)
som.train(X, num_iteration=10000, verbose=False)

# Map a new sample to its BMU position in the 5×5 grid
bmu = som.winner(new_sample)   # returns (row, col)

# Get all BMU positions for the training set
positions = np.array([som.winner(x) for x in X])
```

For 3D output, use a library that supports arbitrary grid dimensions, or implement manually using the weight matrix directly.

---

## Modified SOM for Continuous Output

Standard SOM output is discrete — a grid position, not a continuous vector. For audio control this is problematic (jumps between neurons are audible discontinuities).

A workaround described by Novák (2011): instead of returning the BMU position, take the `n+1` nearest neurons (for n output dimensions) and compute a **weighted average of their positions** using inverse distances as weights:

```python
def continuous_output(som, sample, n_dims=3):
    weights = som.get_weights().reshape(-1, som.get_weights().shape[-1])
    distances = np.linalg.norm(weights - sample, axis=1)
    nearest_idx = np.argsort(distances)[:n_dims + 1]
    inv_dist = 1.0 / (distances[nearest_idx] + 1e-8)
    positions = np.array([np.unravel_index(i, som._weights.shape[:2])
                          for i in nearest_idx], dtype=float)
    return np.average(positions, axis=0, weights=inv_dist)
```

This gives a smoother output but does not guarantee full continuity — it is a compromise.

---

## SOM vs PCA

| | PCA | SOM |
|---|---|---|
| Type | Linear | Non-linear |
| Topology preserved | Globally (variance axes) | Locally (neighbor relationships) |
| Training | One-shot (eigendecomposition) | Iterative (epochs) |
| Output | Continuous vector | Discrete grid position (or interpolated) |
| Parameter sensitivity | Low | High (α, σ, epochs, grid size) |
| C++ portability | Trivial (matrix multiply) | Moderate (weight matrix lookup) |
| Deterministic | Yes | Yes once trained (but training is stochastic) |

---

## Findings from Novák (2011)

Testing on 5-string bass guitar timbres (same note, different string/position):

- PCA slightly outperformed SOM at 3 output dimensions (~28% vs ~35% classification error)
- SOM with higher output dimensionality (7-dim, 2 neurons per dim) outperformed 3D 5×5×5 at similar total neuron count (~16% vs ~28% error) — suggests output dimensionality matters more than neuron count
- PCA + SOM in series did not improve over either alone
- Longer training with slower decay consistently improved SOM results
- The continuous-output modification did not affect classification quality

General conclusion: both methods are viable for timbral dimensionality reduction; PCA is simpler and slightly better in low-dimension configurations.

---

## In This Project

SOM is a reference method — useful to understand and compare against, but not the primary candidate. Reasons:

- Output is discrete without the interpolation workaround, which conflicts with the smoothness requirement
- Parameter sensitivity (epochs, α, σ, grid topology) makes it harder to tune than PCA
- C++ portability is possible (store weight matrix as float array, compute distances at runtime) but more complex than the anchor-based RBF approach
- The anchor-based projection achieves similar non-linearity handling via per-anchor σ with simpler math

Worth benchmarking against as a baseline in the exploration phase.

See also: [PCA.md](PCA.md), [Anchor_Based_Projection.md](Anchor_Based_Projection.md), [RBF.md](RBF.md)
