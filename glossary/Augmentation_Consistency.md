# Augmentation Consistency

A label-free quality metric for audio embeddings. Generate pairs of (original, augmented) audio — same sound with small, perceptually irrelevant modifications — and measure how far apart their vectors are. A good model maps both to nearly the same point; a bad model scatters them.

---

## Intuition

You can't easily define "the right vector" for a sound, but you can define what *shouldn't change* the vector: adding a little noise, shifting the pitch slightly, changing the volume. If two recordings are clearly the same sound, their vectors should be nearly identical.

This gives you an infinite source of test cases requiring no human labeling — just a set of augmentation functions and your audio corpus.

It's the core idea behind contrastive self-supervised learning methods (SimCLR, MoCo, wav2vec 2.0), but used here purely as an evaluation metric, not a training objective.

---

## Standard Augmentations for Audio

| Augmentation | What it does | Max change before it's perceptible |
|---|---|---|
| Additive noise | Add low-level white/pink noise | SNR > ~20 dB |
| Gain change | Multiply amplitude by a constant | ±6 dB typically fine |
| Pitch shift | Shift pitch up/down in cents | ±50–100 cents |
| Time stretch | Speed up/slow down without pitch change | ±5–10% |
| Room impulse | Convolve with a short room response | Small rooms |
| Low-pass filter | Cut high frequencies slightly | Above 8 kHz |
| Micro time-crop | Take a slightly different window from the same clip | Stable timbre required |

Apply these individually and in combination. The augmented version should still be perceived as "the same sound."

---

## The Metric

For a corpus of N audio clips, generate M augmented versions of each:

```
consistency_score = mean over all (original, augmented) pairs of:
    cosine_similarity(embed(original), embed(augmented))
```

Or equivalently using L2 distance:

```
consistency_score = mean( ||embed(original) - embed(augmented)||₂ )
```

Lower L2 (or higher cosine similarity) = better consistency.

Can also break it down per augmentation type to identify which transformations the model handles poorly.

---

## Python Example

```python
import numpy as np
import librosa

def augment_noise(y, sr, snr_db=25):
    signal_power = np.mean(y ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.randn(len(y)) * np.sqrt(noise_power)
    return y + noise

def augment_gain(y, gain_db=3.0):
    return y * (10 ** (gain_db / 20))

def augment_pitch(y, sr, n_steps=0.5):
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)

def augment_stretch(y, rate=1.05):
    return librosa.effects.time_stretch(y, rate=rate)

def consistency_score(embed_fn, audio_clips, sr, augmentors):
    distances = []
    for y in audio_clips:
        v_orig = embed_fn(y, sr)
        for aug_fn in augmentors:
            y_aug = aug_fn(y, sr) if 'sr' in aug_fn.__code__.co_varnames else aug_fn(y)
            v_aug = embed_fn(y_aug, sr)
            distances.append(np.linalg.norm(v_orig - v_aug))
    return np.mean(distances)  # lower is better
```

---

## Interpreting Results

- **Low mean distance** — model is robust to irrelevant variation. Good.
- **High variance across augmentation types** — model handles some transformations well but not others. Diagnose which and adjust the feature extraction pipeline.
- **High distance on gain change** — features are not amplitude-normalized. Fix: normalize RMS before feature extraction.
- **High distance on pitch shift** — chroma features are destabilized. Expected for large shifts; may indicate over-weighting chroma for non-tonal audio.
- **High distance on time stretch** — frame-level aggregation is sensitive to speed. Fix: use statistics robust to tempo (mean + std rather than raw frame sequence).

---

## Relationship to Other Metrics

Augmentation consistency measures **robustness** — insensitivity to irrelevant variation. It does not measure **discriminability** — whether the model can tell different sounds apart. Both are needed:

- High consistency + low discriminability = model maps everything to the same point (useless)
- Low consistency + high discriminability = model is unstable and unreliable

Pair with **k-NN retrieval precision** (see [CLAUDE.md](../CLAUDE.md)) to check both axes.

---

## In This Project

Primary automated quality metric during the exploration phase. No labels required — generate augmentation pairs from any audio corpus. Used to evaluate and compare:
- Different feature vector compositions (MFCC alone vs MFCC + mel + chroma)
- Different anchor counts and σ strategies in the anchor-based projection
- Effect of input normalization choices
