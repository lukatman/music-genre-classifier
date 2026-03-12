"""
Audio feature extraction utilities for music genre classification.

Main responsibilities:
- Convert raw waveforms into log-mel spectrograms.
- Apply per-channel z-score normalization.
"""

from typing import Tuple

import librosa
import numpy as np

from config import SAMPLE_RATE, N_MELS, TARGET_FRAMES


def waveform_to_mel_spectrogram(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    n_fft: int = 2048,
    hop_length: int = 512,
    target_frames: int = TARGET_FRAMES,
) -> np.ndarray:
    """Convert a 1D waveform to a log-mel spectrogram of fixed size."""
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Pad or crop time dimension to `target_frames`
    if mel_db.shape[1] < target_frames:
        pad_width = target_frames - mel_db.shape[1]
        mel_db = np.pad(mel_db, ((0, 0), (0, pad_width)), mode="constant")
    elif mel_db.shape[1] > target_frames:
        mel_db = mel_db[:, :target_frames]

    return mel_db


def zscore_normalize_mel(mel_db: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Z-score normalization per mel bin (channel)."""
    mean = mel_db.mean(axis=1, keepdims=True)
    std = mel_db.std(axis=1, keepdims=True) + eps
    return (mel_db - mean) / std


def waveform_to_normalized_mel(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    target_frames: int = TARGET_FRAMES,
) -> np.ndarray:
    """Full audio preprocessing pipeline for a single waveform."""
    mel_db = waveform_to_mel_spectrogram(
        y,
        sr=sr,
        n_mels=n_mels,
        target_frames=target_frames,
    )
    mel_norm = zscore_normalize_mel(mel_db)
    return mel_norm


