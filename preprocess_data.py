"""
Preprocessing utilities to convert audio files to mel-spectrograms once and save them.

This module preprocesses all audio files to mel-spectrograms and saves them,
so that training can load preprocessed data instead of processing on-the-fly.
"""

import os
from typing import Dict, List

import librosa
import numpy as np
import torch
from tqdm import tqdm

from audio_features import waveform_to_normalized_mel
from config import SAMPLE_RATE, N_MELS, TARGET_FRAMES


def preprocess_and_save_dataset(
    data: List[Dict],
    genre_to_idx: Dict[str, int],
    save_dir: str,
    sr: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    target_frames: int = TARGET_FRAMES,
    verbose: bool = True,
) -> str:
    """
    Preprocess all audio files to mel-spectrograms and save them.
    
    Args:
        data: List of dicts with "path" and "genre" keys
        genre_to_idx: Mapping from genre string to integer index
        save_dir: Directory to save preprocessed data
        sr: Sample rate for audio loading
        n_mels: Number of mel bins
        target_frames: Target number of time frames
        verbose: Whether to show progress bar
    
    Returns:
        Path to the saved preprocessed data file
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Preprocess all files
    preprocessed_data = []
    
    if verbose:
        iterator = tqdm(data, desc="Preprocessing audio files")
    else:
        iterator = data
    
    for item in iterator:
        path = item["path"]
        genre = item["genre"]
        
        try:
            # Load audio
            y, _ = librosa.load(path, sr=sr)
            
            # Convert to normalized mel-spectrogram
            mel_norm = waveform_to_normalized_mel(
                y, sr=sr, n_mels=n_mels, target_frames=target_frames
            )
            
            # Store preprocessed data
            preprocessed_data.append({
                "mel": mel_norm,  # Shape: (n_mels, target_frames)
                "label": genre_to_idx[genre],
                "genre": genre,
                "original_path": path,  # Keep original path for reference
            })
        except Exception as e:
            print(f"Error processing {path}: {e}")
            continue
    
    # Save as a single file using torch.save (efficient for PyTorch)
    save_path = os.path.join(save_dir, "preprocessed_data.pt")
    torch.save({
        "data": preprocessed_data,
        "config": {
            "sr": sr,
            "n_mels": n_mels,
            "target_frames": target_frames,
        }
    }, save_path)
    
    if verbose:
        print(f"\nPreprocessed {len(preprocessed_data)} files")
        print(f"Saved to: {save_path}")
        print(f"Total size: {os.path.getsize(save_path) / (1024**2):.2f} MB")
    
    return save_path


def load_preprocessed_data(load_path: str) -> tuple:
    """
    Load preprocessed data from file.
    
    Args:
        load_path: Path to the saved preprocessed data file
    
    Returns:
        Tuple of (preprocessed_data list, config dict)
    
    Note:
        Uses weights_only=False to allow loading numpy arrays.
        This is safe since we're loading our own preprocessed data.
    """
    data = torch.load(load_path, map_location="cpu", weights_only=False)
    return data["data"], data["config"]

