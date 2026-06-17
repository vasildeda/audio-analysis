# Mel Spectrogram

A 2D representation of audio showing how energy is distributed across frequency bands (on the mel scale) over time. Richer than MFCCs — retains more spectral detail without the final compression step.

---

## Intuition

A regular spectrogram is a heatmap: time on the x-axis, frequency on the y-axis, brightness = energy. A mel spectrogram is the same thing but with the frequency axis warped to match human pitch perception — more resolution at low frequencies, less at high — and with far fewer frequency bins (64 or 128 instead of thousands).

Think of it as a compressed photograph of the sound's frequency content over time. MFCCs are a further-compressed summary of this image; the mel spectrogram retains more detail.

---

## How It's Computed

### 1. STFT (Short-Time Fourier Transform)
Divide audio into overlapping frames, apply FFT to each → time × frequency matrix of complex values.

### 2. Power spectrum
Take magnitude squared → energy at each time-frequency cell.

### 3. Mel filterbank
Apply the same triangular filterbank as in MFCC computation (see [MFCC.md](MFCC.md)), but keep all filter outputs — don't apply DCT. Typically 64 or 128 mel bands.

### 4. Log
Apply log (or dB conversion) for perceptual scaling.

Result: a 2D matrix of shape `(n_mels, n_frames)` — e.g. `(64, 87)` for a 1-second clip.

---

## Python Example

```python
import librosa
import numpy as np

y, sr = librosa.load("audio.wav", sr=22050)

# Shape: (n_mels, n_frames)
mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
mel_db = librosa.power_to_db(mel, ref=np.max)   # convert to dB scale

# Aggregate to a fixed-size vector
mel_mean = np.mean(mel_db, axis=1)  # (64,) — mean energy per mel band over time
mel_std  = np.std(mel_db, axis=1)   # (64,) — variance per band

# Or use the full 2D matrix as input to a CNN
```

---

## As a Feature Vector

For a fixed-size vector: take the mean (and optionally std) across time frames → `(64,)` or `(128,)` vector. This captures the average spectral character of the clip — which frequencies dominate, roughly how bright or dark it is.

For deep learning: feed the full 2D matrix as a single-channel image to a CNN.

---

## Comparison to MFCCs

| | MFCC | Mel Spectrogram |
|---|---|---|
| Size | 13 dims | 64–128 dims (per frame) or aggregated |
| Detail retained | Low — shape only | Medium — band-by-band energy |
| Pitch info | Removed by DCT | Partially retained |
| Common use | Speech, fast baseline | Music, deep learning input |
| C++ complexity | Trivial | Trivial (same filterbank, skip DCT) |

---

## In This Project

Used as the middle component of the 89-dim baseline feature vector (64 mel bands, aggregated as mean over frames). Provides more spectral detail than MFCCs alone — better for distinguishing musical timbres. Combines with MFCC (13-dim) and Chroma (12-dim) to form the input to the anchor-based projection.
