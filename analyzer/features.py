import numpy as np
import librosa


def extract_features(y: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    """Extract a set of time-series feature matrices from a raw audio signal."""
    return {
        "mfcc":   librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13),          # (13, T)
        "mel":    librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64), # (64, T)
        "chroma": librosa.feature.chroma_stft(y=y, sr=sr),               # (12, T)
    }


def aggregate(features: dict[str, np.ndarray]) -> np.ndarray:
    """Collapse time axis by mean → fixed-size vector (89-dim by default)."""
    return np.concatenate([v.mean(axis=1) for v in features.values()])
