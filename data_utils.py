"""
Data loading and preprocessing utilities for GTZAN dataset.

This module handles:
- Downloading/loading the GTZAN dataset from Kaggle
- Creating train/test splits (stratified by genre) - 85/15 split per research
- Building genre label mappings
"""

import glob
import os
from typing import Dict, List, Tuple

import kagglehub
import librosa
import numpy as np


def load_gtzan_dataset(dataset_path: str = None) -> Tuple[List[Dict], str]:
    """
    Load GTZAN dataset from Kaggle or a local path.
    
    Args:
        dataset_path: Optional path to dataset. If None, downloads from Kaggle.
    
    Returns:
        Tuple of (dataset list, genres_dir path)
        Each item in dataset list has keys: "path", "genre"
    """
    if dataset_path is None:
        path = kagglehub.dataset_download("carlthome/gtzan-genre-collection")
    else:
        path = dataset_path
    
    genres_dir = os.path.join(path, "genres")
    
    # Find all audio files
    audio_files = glob.glob(os.path.join(genres_dir, "*", "*.au"))
    
    # Create dataset list
    dataset = []
    for filepath in audio_files:
        genre = filepath.split(os.sep)[-2]  # Extract genre from path
        dataset.append({
            "path": filepath,
            "genre": genre
        })
    
    return dataset, genres_dir


def create_stratified_split(
    dataset: List[Dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = None,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Create stratified train/val/test splits preserving genre distribution.
    
    REVERTED TO 70/15/15 - Using test set for validation (85/15 split) 
    was causing overfitting to test set.
    
    Args:
        dataset: List of dicts with "genre" key
        train_ratio: Fraction for training set (default 0.7)
        val_ratio: Fraction for validation set (default 0.15)
        test_ratio: Fraction for test set (default 0.15)
        random_seed: Optional random seed for reproducibility
    
    Returns:
        Tuple of (train_data, val_data, test_data)
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    
    # Group indices by genre
    genre_to_indices = {}
    for idx, item in enumerate(dataset):
        genre = item["genre"]
        if genre not in genre_to_indices:
            genre_to_indices[genre] = []
        genre_to_indices[genre].append(idx)
    
    train_indices = []
    val_indices = []
    test_indices = []
    
    for genre, idxs in genre_to_indices.items():
        idxs = np.array(idxs)
        np.random.shuffle(idxs)
        n = len(idxs)
        n_train = int(train_ratio * n)
        n_val = int(val_ratio * n)
        
        train_indices.extend(idxs[:n_train])
        val_indices.extend(idxs[n_train:n_train + n_val])
        test_indices.extend(idxs[n_train + n_val:])
    
    train_data = [dataset[i] for i in train_indices]
    val_data = [dataset[i] for i in val_indices]
    test_data = [dataset[i] for i in test_indices]
    
    return train_data, val_data, test_data


def create_genre_mappings(dataset: List[Dict]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    Create mappings between genre strings and integer indices.
    
    Args:
        dataset: List of dicts with "genre" key
    
    Returns:
        Tuple of (genre_to_idx, idx_to_genre) dictionaries
    """
    genres = sorted({item["genre"] for item in dataset})
    genre_to_idx = {genre: idx for idx, genre in enumerate(genres)}
    idx_to_genre = {idx: genre for genre, idx in genre_to_idx.items()}
    return genre_to_idx, idx_to_genre

