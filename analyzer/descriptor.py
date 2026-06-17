import numpy as np
import librosa


def describe_onset(window: np.ndarray, sr: int) -> np.ndarray:
    """
    Compute a continuous descriptor vector for a single attack window.

    Dimensions (total ~22):
      [0:13]  MFCCs mean          — timbre / spectral envelope
      [13]    spectral centroid   — brightness
      [14]    spectral bandwidth  — spread
      [15]    spectral rolloff    — high-frequency energy
      [16]    spectral flatness   — noisiness vs. tonality
      [17]    F0 (Hz, 0=undetected) — pitch
      [18]    F0 confidence       — voiced probability
      [19]    rise_time           — samples to peak amplitude (articulation)
      [20]    peak_amplitude      — loudness of attack
      [21]    H2/H1 ratio         — harmonic richness (overtone strength)
    """
    parts = []

    # MFCCs
    mfcc = librosa.feature.mfcc(y=window, sr=sr, n_mfcc=13)
    parts.append(mfcc.mean(axis=1))

    # Spectral shape
    parts.append([
        librosa.feature.spectral_centroid(y=window, sr=sr).mean(),
        librosa.feature.spectral_bandwidth(y=window, sr=sr).mean(),
        librosa.feature.spectral_rolloff(y=window, sr=sr).mean(),
        librosa.feature.spectral_flatness(y=window).mean(),
    ])

    # Pitch via pyin
    f0, voiced_flag, voiced_prob = librosa.pyin(
        window, sr=sr,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
    )
    f0_mean = float(np.nanmean(f0)) if np.any(voiced_flag) else 0.0
    confidence = float(voiced_prob.mean())
    parts.append([f0_mean, confidence])

    # Attack envelope
    abs_env = np.abs(window)
    peak_idx = int(np.argmax(abs_env))
    rise_time = float(peak_idx)
    peak_amp = float(abs_env[peak_idx])
    parts.append([rise_time, peak_amp])

    # H2/H1 harmonic ratio
    parts.append([_harmonic_ratio(window, sr)])

    return np.concatenate([np.atleast_1d(np.array(p, dtype=float)) for p in parts])


def describe_all(windows: list[np.ndarray], sr: int) -> np.ndarray:
    """Describe every onset window → (N, D) array."""
    return np.stack([describe_onset(w, sr) for w in windows])


def _harmonic_ratio(y: np.ndarray, sr: int) -> float:
    """Ratio of second harmonic energy to fundamental (rough overtone measure)."""
    S = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    if S.shape[1] == 0 or freqs[-1] < 200:
        return 0.0
    energy = S.mean(axis=1)
    h1_bin = int(np.argmax(energy[1:]) + 1)  # skip DC
    h2_bin = min(h1_bin * 2, len(energy) - 1)
    if energy[h1_bin] == 0:
        return 0.0
    return float(energy[h2_bin] / energy[h1_bin])
