# Glossary

Reference documents for concepts used in this project. Each file has a brief summary at the top followed by a practical tutorial.

## Feature Extraction

- [MFCC](MFCC.md) — compact spectral shape descriptor, 13 dims, speech/audio standard
- [Mel Spectrogram](Mel_Spectrogram.md) — energy across mel-scale frequency bands over time, 64 dims
- [Chroma](Chroma.md) — distribution across 12 pitch classes, captures harmonic content, 12 dims
- [DCT](DCT.md) — decorrelating cosine transform used inside MFCC to compress filterbank energies into leading coefficients

## Dimensionality Reduction

- [PCA](PCA.md) — linear projection onto directions of maximum variance; fast, deterministic, but global and linear
- [Incremental PCA](Incremental_PCA.md) — PCA that updates in mini-batches; useful for large corpora and streaming, but projection shifts so unsuitable for inference
- [SOM](SOM.md) — Kohonen Self-Organising Map; non-linear topology-preserving neural net; discrete output requires interpolation workaround for continuous use
- [UMAP](UMAP.md) — non-linear neighborhood-preserving projection; excellent for visualization, not for inference

## Evaluation Metrics

- [Augmentation Consistency](Augmentation_Consistency.md) — label-free quality metric; measures vector stability under perceptually irrelevant audio transformations

## Deep Audio Models

- [wav2vec 2.0](wav2vec2.md) — Meta's self-supervised model; 768-dim contextual vectors from raw audio; quality ceiling benchmark, not for C++ inference

## Projection & Similarity

- [RBF](RBF.md) — Radial Basis Function; Gaussian similarity to a reference point, handles non-linearity via per-center bandwidth
- [Anchor-Based Projection](Anchor_Based_Projection.md) — the candidate approach; map audio to a vector of RBF similarities to reference sounds
