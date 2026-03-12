"""
PyTorch Dataset definitions for the GTZAN music genre dataset.

This module provides a dataset class that loads preprocessed mel-spectrograms,
avoiding CPU-intensive audio loading and mel-spectrogram computation during training.
"""

import random
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from config import SAMPLE_RATE, N_MELS, TARGET_FRAMES, AUGMENT_MIXUP_ALPHA, AUGMENT_MIXUP_PROB


def _time_mask(mel: np.ndarray, max_width: int = 25, num_masks: int = 2) -> np.ndarray:
    """Apply time masking (SpecAugment-style) to a mel-spectrogram."""
    mel = mel.copy()
    num_frames = mel.shape[1]
    for _ in range(num_masks):
        t = np.random.randint(0, max_width + 1)
        if t == 0 or t >= num_frames:
            continue
        t0 = np.random.randint(0, num_frames - t)
        mel[:, t0 : t0 + t] = 0.0
    return mel


def _freq_mask(mel: np.ndarray, max_width: int = 20, num_masks: int = 2) -> np.ndarray:
    """Apply frequency masking (SpecAugment-style) to a mel-spectrogram."""
    mel = mel.copy()
    num_mels = mel.shape[0]
    for _ in range(num_masks):
        f = np.random.randint(0, max_width + 1)
        if f == 0 or f >= num_mels:
            continue
        f0 = np.random.randint(0, num_mels - f)
        mel[f0 : f0 + f, :] = 0.0
    return mel


def apply_mel_augmentations(
    mel: np.ndarray,
    max_time_mask: int = 15,
    max_freq_mask: int = 10,
    num_masks: int = 1
) -> np.ndarray:
    """Apply MILD SpecAugment-style time and frequency masking to a mel-spectrogram.

    This operates in the feature space and is a mild form of data augmentation
    that encourages the model to rely on robust patterns. Settings are kept mild
    to avoid destroying too much information.
    
    Args:
        mel: Mel-spectrogram of shape (n_mels, n_frames)
        max_time_mask: Maximum width of time masks (in frames)
        max_freq_mask: Maximum width of frequency masks (in mel bins)
        num_masks: Number of masks to apply in each dimension
    """
    mel = _time_mask(mel, max_width=max_time_mask, num_masks=num_masks)
    mel = _freq_mask(mel, max_width=max_freq_mask, num_masks=num_masks)
    return mel


class GTZANDataset(Dataset):
    """
    GTZAN Dataset that loads preprocessed mel-spectrograms.
    
    This dataset loads preprocessed mel-spectrograms from disk, avoiding
    CPU-intensive audio loading and mel-spectrogram computation during training.
    Mixup is now handled in the training loop on GPU for better performance.
    
    Note: Data must be preprocessed using preprocess_data.py before using this dataset.
    """

    def __init__(
        self,
        preprocessed_data: List[Dict],
        genre_to_idx: Dict[str, int],
        sr: int = SAMPLE_RATE,
        augment: bool = False,
    ):
        """
        Args:
            preprocessed_data: List of dicts with "mel", "label", "original_path" keys
            genre_to_idx: Mapping from genre string to integer index
            sr: Sample rate (for reference)
            augment: Whether to apply augmentation (SpecAugment)
        """
        self.preprocessed_data = preprocessed_data
        self.genre_to_idx = genre_to_idx
        self.sr = sr
        self.augment = augment

    def __len__(self) -> int:
        return len(self.preprocessed_data)

    def __getitem__(self, idx: int):
        item = self.preprocessed_data[idx]
        
        # Load preprocessed mel-spectrogram (already normalized)
        mel = item["mel"]  # Shape: (n_mels, target_frames)
        label = item["label"]
        
        # Apply MILD SpecAugment-style masking on mel-spectrogram for training
        # RE-ENABLED with VERY MILD settings
        if self.augment:
            mel = apply_mel_augmentations(mel, 
                                          max_time_mask=10,  # Reduced from 15
                                          max_freq_mask=8,   # Reduced from 10
                                          num_masks=1)

        return {
            "mel": torch.tensor(mel, dtype=torch.float32).unsqueeze(0),  # (1, n_mels, target_frames)
            "label": torch.tensor(label, dtype=torch.long),
        }