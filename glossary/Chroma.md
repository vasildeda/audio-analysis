# Chroma (Chromagram)

A 12-dimensional representation of audio that captures the distribution of energy across the 12 pitch classes of Western music (C, C#, D, D#, E, F, F#, G, G#, A, A#, B), regardless of octave.

---

## Intuition

A chroma vector answers: "which notes are being played right now?" It doesn't care about octave — a C played in any octave contributes to the same "C" bin. This makes it useful for capturing harmonic and tonal content (chords, key, melodic character) independently of register or timbre.

It's orthogonal to MFCCs and mel spectrograms: those capture *how* a sound sounds (timbre), chroma captures *what notes* are present (pitch content).

---

## How It's Computed

### 1. Frequency spectrum
Same starting point as mel spectrogram — compute the power spectrum via STFT.

### 2. Map frequencies to pitch classes
Each frequency bin is mapped to one of 12 pitch classes using the equal-tempered scale (A4 = 440 Hz). All octaves of a pitch class are summed together.

### 3. Result
A 12-element vector, one value per pitch class, showing relative energy. Values are typically normalized so the max is 1.

---

## Python Example

```python
import librosa
import numpy as np

y, sr = librosa.load("audio.wav", sr=22050)

# Shape: (12, n_frames)
chroma = librosa.feature.chroma_stft(y=y, sr=sr)

# Aggregate to a fixed-size vector
chroma_mean = np.mean(chroma, axis=1)  # (12,)
```

---

## Variants

**chroma_stft** — basic, from FFT. Fast.

**chroma_cqt** — uses Constant-Q Transform instead of FFT. Better frequency resolution at low pitches, more musically accurate. Slightly slower.

**chroma_cens** — adds normalization steps that make it more robust to dynamics and articulation. Better for chord/key detection.

---

## Strengths

- Captures harmonic content independent of timbre — complements MFCC/mel
- Compact (12 dims)
- Very fast to compute
- Interpretable — each dimension is a named note

## Limitations

- Only useful for tonal/musical audio — meaningless for noise, drums, atonal sound design
- Sensitive to tuning — audio not tuned to A=440 Hz produces smeared chroma
- Octave information is lost by design

---

## In This Project

Third component of the 89-dim baseline feature vector (12 dims, mean-aggregated). Adds harmonic/tonal information not captured by MFCC or mel spectrogram — useful for distinguishing, e.g., a major chord from a minor chord that might look similar spectrally.

For purely timbral/textural audio (noise, percussion, atonal synthesis), chroma may contribute little — worth evaluating its weight in the anchor projection.
