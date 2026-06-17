import numpy as np
import librosa


def detect_onsets(y: np.ndarray, sr: int, backtrack: bool = True) -> np.ndarray:
    """Return onset times in seconds."""
    onset_frames = librosa.onset.onset_detect(
        y=y, sr=sr,
        units="frames",
        backtrack=backtrack,
        pre_max=3, post_max=3, pre_avg=3, post_avg=5, delta=0.07, wait=10,
    )
    return librosa.frames_to_time(onset_frames, sr=sr)


def extract_attack_windows(
    y: np.ndarray,
    sr: int,
    onset_times: np.ndarray,
    attack_ms: float = 80.0,
) -> list[np.ndarray]:
    """Slice a short attack window starting at each onset."""
    attack_samples = int(sr * attack_ms / 1000)
    windows = []
    for t in onset_times:
        start = int(t * sr)
        end = min(start + attack_samples, len(y))
        window = y[start:end]
        # zero-pad if too short (e.g. last onset near end of file)
        if len(window) < attack_samples:
            window = np.pad(window, (0, attack_samples - len(window)))
        windows.append(window)
    return windows
