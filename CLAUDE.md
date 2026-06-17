# hello_analyze

Audio tokenization/analysis project — exploring models for representing audio as multi-dimensional vectors.

## Approach

Exploration phase: iterate over approaches in Jupyter notebooks before any real implementation. No premature abstraction.

Baseline: MFCC (13-dim) + mel-spectrogram (64-dim) + chroma (12-dim) aggregated over time = 89-dim vector. Can swap in wav2vec2 for 768-dim contextual vectors.

C++ comes later — once the model architecture is locked and latency matters (real-time audio), use ONNX Runtime or libtorch.

## Hard Constraints

- **Deterministic output**: same audio input must always produce the same vector. No adaptive or shifting projections at inference time. A timbre that maps to `(0.3, 0.4)` must never map to `(0.9, 0.8)` after an update.
- **C++ / VST target**: the final implementation must run in C++ as a VST plugin for real-time audio. Every design decision in Python must have a viable C++ equivalent. Avoid approaches that depend on Python-only libraries with no C++ port.
- **No ML runtime in C++**: pre-trained deep models (wav2vec2, EnCodec) require libtorch or ONNX Runtime in C++ — too heavy for a VST. The final projection must be expressible as plain linear algebra (matrix multiplies, distance computations) so the only artifact exported from Python is a float matrix, not a model file.
- **Frozen projection at inference**: any dimensionality reduction (PCA, UMAP, autoencoder) must be trained offline and frozen before deployment. Online/adaptive projections are only valid during the offline training phase.

## I/O Specification

**Input:** continuous audio stream (sample rate TBD), processed in fixed-size windows/buffers. Window size is itself a metric — larger windows give more context for feature extraction but increase latency.

**Output:** stream of fixed-dimensionality float vectors, one per window. Dimensionality is configurable (no fixed target).

## Desired Properties

1. **Compactness** — perceptually similar audio → nearby vectors
2. **Discriminability** — perceptually different audio → distant vectors
3. **Temporal smoothness** — gradual timbral change → gradual vector movement; stable timbre → low frame-to-frame variance
4. **Robustness** — perceptually irrelevant variation (mic noise, slight level/pitch change) → negligible vector change
5. **Determinism** — same input always produces the same vector (hard constraint, see below)

## Quality Metrics

- **Augmentation consistency** — generate `(original, augmented)` pairs (noise, slight pitch shift, time stretch, level change); measure distance between their vectors. Lower = better robustness. No labels needed, infinite test cases.
- **k-NN retrieval precision** — query with a sound, check if k nearest neighbors are perceptually similar. Requires a small hand-labeled reference set.
- **Linear probe accuracy** — logistic regression trained on frozen vectors for a simple classification task (instrument family, broad genre). High accuracy = meaningful structure encoded.
- **Trajectory smoothness** — frame-to-frame vector delta during stable timbre (should be low) vs during genuine timbral change (should be high).
- **Compute latency** — wall-clock time to produce one output vector from one input window, measured in C++. Must fit within the VST block size budget.
- **Window size (capture latency)** — minimum audio buffer needed for a valid output. Directly determines how quickly the system reacts to timbral changes. Shorter = more responsive but less context for feature extraction.

## Candidate Approach: Anchor-Based Projection

Map audio to a vector of similarities/distances against a fixed set of curated reference sounds (anchors). Each dimension = "how close is this to anchor N." Properties:
- Fully deterministic and interpretable
- No training required — anchors are hand-curated or selected from data
- Trivially implementable in C++ (compute features, then distances)
- New anchors extend the space without invalidating old dimensions
- Adaptive/EMA techniques can inform anchor selection offline, not at runtime
- Use **RBF (Gaussian) similarity** instead of raw distance: `output_i = exp(-||x - anchor_i||² / (2σ_i²))` where each anchor has its own bandwidth `σ_i`. This handles non-linearity — perceptually rich regions of feature space have high local variance in a small volume; a small `σ` makes those anchors sensitive to fine differences there. `σ_i` set as median distance to k-NN of each anchor. Still plain float arithmetic in C++.

## Application Modules

The general framework (feature extraction → anchor projection → output vector) is built to be reusable. Specific use cases are separate modules built on top, each with their own constraints:

### Accordion reed detection
- **Source:** fixed vocabulary of known accordion reeds (known pitch per reed)
- **Task:** per reed — is it sounding? how much bellows pressure?
- **Hard constraint:** 128-sample audio callback (~2.9ms at 44100Hz) — no ring buffer accumulation
- **Usable features at 128 samples:** RMS/energy, spectral centroid (coarse), band energy ratios, zero-crossing rate
- **Chroma not usable** — 128-sample FFT has ~345Hz bin width, too coarse for pitch class distinction
- **Likely model:** small per-reed classifier/regressor (linear or tiny MLP) trained on known reed recordings at varying pressures

### Percussion analysis
- TBD — longer windows acceptable, transient detection central

### Voice analysis
- TBD

## Research Directions

### Transient-based prediction (latency reduction)
Rather than waiting for a full analysis window to complete, predict the stable timbral output vector from the early attack transient of a note. The attack contains substantial information about final timbre — a listener can identify an instrument from the first few milliseconds.

Approach: train a small model (linear regression, MLP, or causal RNN) on pairs of `(short transient window, full-window anchor vector)`. At inference, emit a prediction as soon as the transient is detectable, then refine as more signal arrives.

Goal: cut latency from one full analysis window (~18–46 ms, per Novák) down to the length of a detectable transient (~5–10 ms).

Key difference from self-supervised models like wav2vec 2.0: no bidirectional context, no semantic meaning — purely causal, purely predictive. The prediction target is the anchor-based vector, not a language token.

Metrics to evaluate: prediction error vs. final vector as a function of transient length; whether earlier predictions are stable enough to be useful for synthesis control.

## Prior Art

**Novák, Filip (2011) — Metody analýzy zvukového signálu.** Diploma thesis, ČZU Praha.
`/Users/vasil/Documents/Knihovna/DSP/Filip Novák - Metody analýzy zvukového signálu.pdf`

Directly relevant — almost identical problem statement (monophonic instrument → compact timbral vector → VST/C++ production). Key findings:

- Tested PCA vs SOM (Kohonen maps) on 5-string bass guitar; PCA slightly better at 3 output dims (~28% vs ~35% classification error using a meta-model neural net)
- Complete feature set outperforms selective subsets; spectral features are the best single subset
- Training on tonal frames only (filtering silence/noise) significantly improves results
- SOM with higher output dimensionality (7-dim) outperformed 3D at same neuron count (~16% error) — dimensionality matters more than neuron count
- PCA + SOM in series gave no improvement over either alone
- **Flexible frame (variable-length window):** adapting frame size to detected F0 reduces latency from 46 ms to ~18 ms with comparable accuracy — directly supports our window-size-as-metric constraint
- Autoencoders and deep belief networks mentioned as untested alternatives

## Structure

```
analyzer/          Python module (feature extraction, projection, onset detection)
  features.py      MFCC + mel + chroma extraction and aggregation
  descriptor.py    22-dim onset descriptor (attack windows)
  onsets.py        onset detection and attack window slicing
  projection.py    anchor fitting and RBF projection
  tokenizer.py     convenience: load file → vector
notebooks/         one notebook per experiment (run in order)
  01_features      extract and visualize feature vectors
  02_feature_space UMAP visualization of feature space
  03_anchors       fit anchor projection, save to models/
  04_metrics       augmentation consistency, smoothness, k-NN retrieval
  05_wav2vec2      quality ceiling comparison
  06_transient     transient-based latency reduction experiment
data/              input audio files + intermediate numpy arrays (.gitignored for audio)
models/            trained artifacts: anchors.npy, sigmas.npy, scaler.pkl (.gitignored)
glossary/          concept reference documents
```

## Stack

- Audio I/O: `librosa`
- Feature extraction: `librosa` (MFCCs, mel-spectrograms, chroma)
- Deep embeddings (benchmark only): `transformers` + `wav2vec2`
- Vector ops: `numpy`
- ML utilities: `sklearn`
- Visualization: `matplotlib`, `librosa.display`, `umap-learn`
