import numpy as np
import librosa

from .features import extract_features, aggregate


def vectorize(path: str, sr: int = 44100) -> np.ndarray:
    """Load an audio file and return a fixed-size feature vector."""
    y, sr = librosa.load(path, sr=sr, mono=True)
    features = extract_features(y, sr)
    return aggregate(features)
