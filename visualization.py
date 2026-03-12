"""
Visualization utilities for music genre classification project.

This module provides functions for:
- Plotting training curves
- Visualizing audio preprocessing pipeline
- Creating dataset analysis plots
- Confusion matrices and classification reports
"""

import os
from typing import Dict, List

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from audio_features import waveform_to_normalized_mel


def plot_training_curves(history: Dict[str, list], figsize: tuple = (10, 4)):
    """Plot training and validation loss and accuracy curves."""
    epochs = range(1, len(history["train_loss"]) + 1)
    
    plt.figure(figsize=figsize)
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Train")
    plt.plot(epochs, history["val_loss"], label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and validation loss")
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], label="Train")
    plt.plot(epochs, history["val_acc"], label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and validation accuracy")
    plt.legend()
    
    plt.tight_layout()
    plt.show()


def visualize_preprocessing_example(
    dataset,
    index: int = 0,
    figsize: tuple = (12, 12),
):
    """
    Visualize the preprocessed mel-spectrogram for a single sample.
    
    Shows:
    1. Raw waveform loaded from disk (if original path available)
    2. Normalized log-mel spectrogram (preprocessed, CNN input)
    """
    # Get preprocessed data item
    item_meta = dataset.preprocessed_data[index]
    raw_path = item_meta.get("original_path")
    raw_genre = item_meta.get("genre", "unknown")
    
    # Get processed sample
    sample = dataset[index]
    mel_norm = sample["mel"].squeeze(0).numpy()  # (128, 130)
    
    # Load raw waveform if path available
    if raw_path:
        y_raw, sr_raw = librosa.load(raw_path, sr=dataset.sr)
        
        fig, axes = plt.subplots(2, 1, figsize=(figsize[0], figsize[1] * 0.5))
        
        # Panel 1: Raw waveform
        t_raw = np.linspace(0, len(y_raw) / sr_raw, num=len(y_raw))
        axes[0].plot(t_raw, y_raw, linewidth=0.8)
        axes[0].set_title(f"Raw waveform (genre: {raw_genre}, sr={sr_raw} Hz)")
        axes[0].set_xlabel("Time [s]")
        axes[0].set_ylabel("Amplitude")
        
        # Panel 2: Normalized log-mel spectrogram (preprocessed)
        img = axes[1].imshow(mel_norm, origin="lower", aspect="auto", cmap="magma")
        axes[1].set_title("Normalized log-mel spectrogram (preprocessed, CNN input)")
        axes[1].set_xlabel("Time frames")
        axes[1].set_ylabel("Mel bins")
        fig.colorbar(img, ax=axes[1])
    else:
        # No original path, just show the mel-spectrogram
        fig, ax = plt.subplots(1, 1, figsize=(figsize[0], figsize[1] * 0.25))
        img = ax.imshow(mel_norm, origin="lower", aspect="auto", cmap="magma")
        ax.set_title(f"Preprocessed mel-spectrogram (genre: {raw_genre})")
        ax.set_xlabel("Time frames")
        ax.set_ylabel("Mel bins")
        fig.colorbar(img, ax=ax)
    
    plt.tight_layout()
    plt.show()


def plot_dataset_split(train_data: List[Dict], test_data: List[Dict], val_data: List[Dict] = None):
    """
    Create a table and stacked bar plot showing dataset split per genre.
    
    Supports both 85/15 (train/test) and 70/15/15 (train/val/test) splits.
    
    Args:
        train_data: Training data list
        test_data: Test data list
        val_data: Optional validation data list (for backward compatibility)
    """
    def count_by_genre(data, split_name):
        return pd.Series([item["genre"] for item in data], name=split_name).value_counts()
    
    train_counts = count_by_genre(train_data, "Train")
    test_counts = count_by_genre(test_data, "Test")
    
    # Support both 2-way and 3-way splits
    if val_data is not None:
        val_counts = count_by_genre(val_data, "Val")
        df = pd.concat([train_counts, val_counts, test_counts], axis=1).fillna(0).astype(int)
        title = "GTZAN dataset: Train/Val/Test distribution per genre"
    else:
        df = pd.concat([train_counts, test_counts], axis=1).fillna(0).astype(int)
        title = "GTZAN dataset: Train/Test distribution per genre (85/15 split)"
    
    df.index.name = "genre"
    
    # Display table
    print("Dataset split per genre:")
    print(df)
    print(f"\nTotal samples: Train={len(train_data)}, Test={len(test_data)}", end="")
    if val_data:
        print(f", Val={len(val_data)}")
    else:
        print()
    
    # Stacked bar plot
    plt.figure(figsize=(10, 4))
    df.plot(kind="bar", stacked=True)
    plt.ylabel("Number of clips")
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()
    
    return df


def plot_genre_spectrograms(
    train_data: List[Dict],
    idx_to_genre: Dict[int, str],
    n_cols: int = 5,
    figsize: tuple = (15, 8),
):
    """Plot normalized mel-spectrograms for one example per genre."""
    # Pick one example per genre
    examples_by_genre = {}
    for item in train_data:
        g = item["genre"]
        if g not in examples_by_genre:
            examples_by_genre[g] = item
        if len(examples_by_genre) == 10:
            break
    
    genres_list = sorted(examples_by_genre.keys())
    
    plt.figure(figsize=figsize)
    n_rows = int(np.ceil(len(genres_list) / n_cols))
    
    for i, genre in enumerate(genres_list):
        path = examples_by_genre[genre]["path"]
        y, sr = librosa.load(path, sr=22050)
        mel_norm = waveform_to_normalized_mel(y, sr=sr, n_mels=128, target_frames=130)
        
        ax = plt.subplot(n_rows, n_cols, i + 1)
        ax.imshow(mel_norm, origin="lower", aspect="auto", cmap="magma")
        ax.set_title(genre)
        ax.axis("off")
    
    plt.suptitle("Normalized mel-spectrograms: one example per genre", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    idx_to_genre: Dict[int, str],
    figsize: tuple = (8, 6),
):
    """Plot confusion matrix with genre labels."""
    cm = confusion_matrix(y_true, y_pred)
    genre_names = [idx_to_genre[i] for i in range(len(idx_to_genre))]
    
    plt.figure(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=genre_names,
        yticklabels=genre_names,
        cmap="Blues",
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion matrix on GTZAN test set")
    plt.tight_layout()
    plt.show()

