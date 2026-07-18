# DCT — Discrete Cosine Transform

A transform that expresses a sequence of values as a sum of cosine waves at different frequencies. In audio analysis, it is used to decorrelate a set of filterbank energies and concentrate the useful information into a small number of leading coefficients.

---

## Intuition

Adjacent mel filterbank outputs are highly correlated — if one band is loud, its neighbours usually are too. The DCT rotates the data so the new axes (cosine components) are uncorrelated. The first few components capture the broad spectral shape; later components encode increasingly fine detail. Keeping only the first 13 (discarding the rest) is both a compression and a noise reduction step.

A useful analogy: the DCT is to spectral envelopes what Fourier analysis is to time-domain signals — it finds the most compact basis for the data.

---

## Role in MFCC Computation

The DCT is step 5 of the MFCC pipeline:

```
audio frame → FFT → mel filterbank → log → DCT → keep first 13 coefficients
```

The output coefficients are the MFCCs. Coefficient 0 is approximately the mean log energy (overall loudness). Coefficients 1–2 capture the broadest spectral tilt (bright vs. dark). Higher coefficients encode progressively finer texture, and are usually discarded.

---

## Why DCT and Not DFT?

The standard Discrete Fourier Transform produces complex numbers and assumes the signal is periodic. The DCT-II (the variant used in MFCCs) produces real numbers and implicitly assumes a mirror-symmetric extension of the signal — which is a better fit for a filterbank energy envelope that is always positive and has no meaningful periodicity.

---

## In This Project

Used implicitly inside `librosa.feature.mfcc`, which computes the mel filterbank energies and then applies DCT-II internally. The 13-dim MFCC vector is the direct output of this step.

See [MFCC.md](MFCC.md) and [Mel_Spectrogram.md](Mel_Spectrogram.md).
