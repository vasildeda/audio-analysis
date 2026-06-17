# MFCC — Mel-Frequency Cepstral Coefficients

A compact numerical description of the short-term spectral shape of audio, designed to match how human hearing perceives sound. The standard feature for speech and audio analysis for decades.

---

## Intuition

Your ear doesn't hear frequencies linearly — doubling the frequency doesn't sound like "twice as high." Low frequencies are perceived with much finer detail than high ones. MFCCs account for this by compressing the frequency axis using the **mel scale** (which mirrors human pitch perception), then further compressing with a cosine transform to produce a small set of coefficients that describe the overall shape (not the fine detail) of the spectrum.

The result: 13 numbers that capture the timbre of a 20–30ms audio frame — bright vs dark, nasal vs open, buzzy vs smooth — without caring about the exact pitch or loudness.

---

## How They're Computed (Step by Step)

### 1. Frame the audio
Divide the signal into overlapping short windows (~25ms, every ~10ms). Each frame is processed independently.

### 2. FFT → power spectrum
Apply a Fast Fourier Transform to get the frequency content of the frame. Square the magnitudes to get the power spectrum.

### 3. Mel filterbank
Apply a bank of triangular filters spaced on the mel scale (dense at low frequencies, sparse at high). Each filter outputs one number — the energy in that frequency band. Typically 26–40 filters.

### 4. Log
Take the log of each filter output. This matches how loudness is perceived (decibels are logarithmic) and compresses the dynamic range.

### 5. DCT (Discrete Cosine Transform)
Apply a cosine transform to the log filterbank energies. This decorrelates the coefficients and lets you keep just the first N (typically 13) — which capture overall spectral shape — discarding higher ones that capture fine-grained detail.

The result: 13 numbers per frame.

---

## Common Extensions

**Delta and delta-delta coefficients** — first and second derivatives of MFCCs over time. Appending these gives 39 values and captures how the timbre is changing, not just its current state.

**Aggregation over time** — for a fixed-size vector from a variable-length clip, take the mean (and optionally std) of MFCCs across all frames.

---

## Python Example

```python
import librosa
import numpy as np

y, sr = librosa.load("audio.wav", sr=22050)

# Per-frame MFCCs: shape (n_mfcc, n_frames)
mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

# Aggregate to a fixed-size vector
mfcc_mean = np.mean(mfccs, axis=1)   # (13,)
mfcc_std  = np.std(mfccs, axis=1)    # (13,)
feature_vector = np.concatenate([mfcc_mean, mfcc_std])  # (26,)
```

---

## Strengths

- Very fast to compute — standard DSP, no ML
- Compact (13 dims)
- Robust: captures timbre without being distracted by pitch or loudness
- Trivially portable to C++ (FFTW + a filterbank matrix)
- Well-understood, decades of literature

## Limitations

- Discards pitch information by design — not useful for melody tasks
- Captures spectral shape only; no temporal dynamics beyond delta features
- Designed for speech — misses harmonics, transients, and texture important in music
- Low-resolution: 13 numbers is very compressed; fine timbral differences may be lost

---

## In This Project

Used as one component of the baseline feature vector:
- MFCC (13-dim) + mel-spectrogram (64-dim) + chroma (12-dim) = 89-dim input to the anchor-based projection
- Fast to compute in real-time, trivial to port to C++
- See [Mel_Spectrogram.md](Mel_Spectrogram.md) and [Chroma.md](Chroma.md) for the other components
