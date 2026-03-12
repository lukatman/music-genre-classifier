"""
Training and evaluation utilities for music genre classification.

This module provides:
- Training loop with validation
- Model evaluation on test set
- Early stopping and model checkpointing
- GPU-based mixup augmentation
"""

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def collate_mel_only(batch):
    """Collate function for DataLoader that extracts mel spectrograms and labels."""
    mels = torch.stack([item["mel"] for item in batch], dim=0)  # (B, 1, 128, 130)
    labels = torch.stack([item["label"] for item in batch], dim=0)  # (B,)
    return {"mel": mels, "label": labels}


def mixup_data(x, y, alpha=0.4):
    """Apply mixup augmentation on GPU.
    
    Returns mixed inputs, pairs of targets, and lambda for loss calculation.
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Compute mixup loss."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_mixup: bool = True,
    mixup_alpha: float = 0.3,
    mixup_prob: float = 0.15,
) -> Dict[str, float]:
    """Train for one epoch and return metrics."""
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0
    
    for batch in train_loader:
        inputs = batch["mel"].to(device)
        targets = batch["label"].to(device)
        
        # Apply mixup with probability
        if use_mixup and np.random.random() < mixup_prob:
            inputs, targets_a, targets_b, lam = mixup_data(inputs, targets, mixup_alpha)
            
            optimizer.zero_grad()
            logits = model(inputs)
            loss = mixup_criterion(criterion, logits, targets_a, targets_b, lam)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # For accuracy, use the primary target
            running_correct += (logits.argmax(dim=1) == targets_a).sum().item()
        else:
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            running_correct += (logits.argmax(dim=1) == targets).sum().item()
        
        running_loss += loss.item() * targets.size(0)
        running_total += targets.size(0)
    
    train_loss = running_loss / running_total
    train_acc = running_correct / running_total
    
    return {"loss": train_loss, "acc": train_acc}


def validate_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Validate for one epoch and return metrics."""
    model.eval()
    val_loss_sum = 0.0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for batch in val_loader:
            inputs = batch["mel"].to(device)
            targets = batch["label"].to(device)
            
            logits = model(inputs)
            loss = criterion(logits, targets)
            
            val_loss_sum += loss.item() * targets.size(0)
            val_correct += (logits.argmax(dim=1) == targets).sum().item()
            val_total += targets.size(0)
    
    val_loss = val_loss_sum / val_total
    val_acc = val_correct / val_total
    
    return {"loss": val_loss, "acc": val_acc}


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    device: torch.device,
    num_epochs: int,
    patience: int = 15,
    best_model_path: str = "best_model.pth",
    use_mixup: bool = True,
    mixup_alpha: float = 0.4,
    mixup_prob: float = 0.5,
    verbose: bool = True,
    monitor_metric: str = "accuracy",  # NEW: "accuracy" or "loss"
) -> Dict[str, list]:
    """
    Full training loop with early stopping and checkpointing.
    
    Args:
        monitor_metric: Metric to monitor for early stopping and checkpointing.
                       "accuracy" (default, better for small datasets with overfitting)
                       "loss" (traditional, better for well-calibrated models)
    
    Returns:
        Dictionary with keys: "train_loss", "val_loss", "train_acc", "val_acc"
    """
    # Initialize based on metric being monitored
    if monitor_metric == "accuracy":
        best_val_metric = -np.inf  # Maximize accuracy
    else:  # loss
        best_val_metric = np.inf   # Minimize loss
    
    epochs_no_improve = 0
    
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    
    for epoch in range(1, num_epochs + 1):
        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device,
            use_mixup=use_mixup, mixup_alpha=mixup_alpha, mixup_prob=mixup_prob
        )
        
        # Validate
        val_metrics = validate_epoch(model, val_loader, criterion, device)
        
        # Update scheduler (still use loss for scheduler)
        if scheduler is not None:
            scheduler.step(val_metrics["loss"])
        
        # Record history
        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_acc"].append(train_metrics["acc"])
        history["val_acc"].append(val_metrics["acc"])
        
        # Early stopping and checkpointing based on chosen metric
        improved = False
        if monitor_metric == "accuracy":
            # Maximize accuracy - save if current is better than best by threshold
            if val_metrics["acc"] > best_val_metric + 1e-4:
                best_val_metric = val_metrics["acc"]
                improved = True
        else:  # loss
            # Minimize loss - save if current is lower than best by threshold
            if val_metrics["loss"] < best_val_metric - 1e-4:
                best_val_metric = val_metrics["loss"]
                improved = True
        
        if improved:
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            epochs_no_improve += 1
        
        if verbose:
            metric_str = f"val_{monitor_metric[:3]}"  # "val_acc" or "val_los"
            print(
                f"Epoch {epoch:02d}/{num_epochs} "
                f"- train_loss: {train_metrics['loss']:.4f}, train_acc: {train_metrics['acc']:.3f} "
                f"- val_loss: {val_metrics['loss']:.4f}, val_acc: {val_metrics['acc']:.3f} "
                f"- epochs_no_improve: {epochs_no_improve}"
            )
        
        if epochs_no_improve >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch} (no val {monitor_metric} improvement for {patience} epochs).")
            break
    
    if verbose:
        metric_name = "accuracy" if monitor_metric == "accuracy" else "loss"
        print(f"Best validation {metric_name}: {best_val_metric:.4f}")
    
    return history


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """
    Evaluate model on test set and return predictions and targets.
    
    Returns:
        Dictionary with keys: "predictions", "targets"
    """
    model.eval()
    all_targets = []
    all_preds = []
    
    with torch.no_grad():
        for batch in test_loader:
            inputs = batch["mel"].to(device)
            targets = batch["label"].to(device)
            
            logits = model(inputs)
            preds = logits.argmax(dim=1)
            
            all_targets.append(targets.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
    
    return {
        "predictions": np.concatenate(all_preds),
        "targets": np.concatenate(all_targets),
    }

# """
# Training and evaluation utilities for music genre classification.

# This module provides:
# - Training loop with validation
# - Model evaluation on test set
# - Early stopping and model checkpointing
# """

# from typing import Dict, Optional

# import numpy as np
# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader


# def collate_mel_only(batch):
#     """Collate function for DataLoader that extracts mel spectrograms and labels."""
#     mels = torch.stack([item["mel"] for item in batch], dim=0)  # (B, 1, 128, 130)
#     labels = torch.stack([item["label"] for item in batch], dim=0)  # (B,)
#     return {"mel": mels, "label": labels}


# def train_epoch(
#     model: nn.Module,
#     train_loader: DataLoader,
#     criterion: nn.Module,
#     optimizer: torch.optim.Optimizer,
#     device: torch.device,
# ) -> Dict[str, float]:
#     """Train for one epoch and return metrics."""
#     model.train()
#     running_loss = 0.0
#     running_correct = 0
#     running_total = 0
    
#     for batch in train_loader:
#         inputs = batch["mel"].to(device)
#         targets = batch["label"].to(device)
        
#         optimizer.zero_grad()
#         logits = model(inputs)
#         loss = criterion(logits, targets)
#         loss.backward()
#         optimizer.step()
        
#         running_loss += loss.item() * targets.size(0)
#         running_correct += (logits.argmax(dim=1) == targets).sum().item()
#         running_total += targets.size(0)
    
#     train_loss = running_loss / running_total
#     train_acc = running_correct / running_total
    
#     return {"loss": train_loss, "acc": train_acc}


# def validate_epoch(
#     model: nn.Module,
#     val_loader: DataLoader,
#     criterion: nn.Module,
#     device: torch.device,
# ) -> Dict[str, float]:
#     """Validate for one epoch and return metrics."""
#     model.eval()
#     val_loss_sum = 0.0
#     val_correct = 0
#     val_total = 0
    
#     with torch.no_grad():
#         for batch in val_loader:
#             inputs = batch["mel"].to(device)
#             targets = batch["label"].to(device)
            
#             logits = model(inputs)
#             loss = criterion(logits, targets)
            
#             val_loss_sum += loss.item() * targets.size(0)
#             val_correct += (logits.argmax(dim=1) == targets).sum().item()
#             val_total += targets.size(0)
    
#     val_loss = val_loss_sum / val_total
#     val_acc = val_correct / val_total
    
#     return {"loss": val_loss, "acc": val_acc}


# def train_model(
#     model: nn.Module,
#     train_loader: DataLoader,
#     val_loader: DataLoader,
#     criterion: nn.Module,
#     optimizer: torch.optim.Optimizer,
#     scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
#     device: torch.device,
#     num_epochs: int,
#     patience: int = 7,
#     best_model_path: str = "best_model.pth",
#     verbose: bool = True,
# ) -> Dict[str, list]:
#     """
#     Full training loop with early stopping and checkpointing.
    
#     Returns:
#         Dictionary with keys: "train_loss", "val_loss", "train_acc", "val_acc"
#     """
#     best_val_loss = np.inf
#     epochs_no_improve = 0
    
#     history = {
#         "train_loss": [],
#         "val_loss": [],
#         "train_acc": [],
#         "val_acc": [],
#     }
    
#     for epoch in range(1, num_epochs + 1):
#         # Train
#         train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        
#         # Validate
#         val_metrics = validate_epoch(model, val_loader, criterion, device)
        
#         # Update scheduler
#         if scheduler is not None:
#             scheduler.step(val_metrics["loss"])
        
#         # Record history
#         history["train_loss"].append(train_metrics["loss"])
#         history["val_loss"].append(val_metrics["loss"])
#         history["train_acc"].append(train_metrics["acc"])
#         history["val_acc"].append(val_metrics["acc"])
        
#         # Early stopping and checkpointing
#         if val_metrics["loss"] < best_val_loss - 1e-4:
#             best_val_loss = val_metrics["loss"]
#             epochs_no_improve = 0
#             torch.save(model.state_dict(), best_model_path)
#         else:
#             epochs_no_improve += 1
        
#         if verbose:
#             print(
#                 f"Epoch {epoch:02d}/{num_epochs} "
#                 f"- train_loss: {train_metrics['loss']:.4f}, train_acc: {train_metrics['acc']:.3f} "
#                 f"- val_loss: {val_metrics['loss']:.4f}, val_acc: {val_metrics['acc']:.3f} "
#                 f"- epochs_no_improve: {epochs_no_improve}"
#             )
        
#         if epochs_no_improve >= patience:
#             if verbose:
#                 print(f"Early stopping at epoch {epoch} (no val loss improvement for {patience} epochs).")
#             break
    
#     if verbose:
#         print(f"Best validation loss: {best_val_loss:.4f}")
    
#     return history


# def evaluate_model(
#     model: nn.Module,
#     test_loader: DataLoader,
#     device: torch.device,
# ) -> Dict[str, np.ndarray]:
#     """
#     Evaluate model on test set and return predictions and targets.
    
#     Returns:
#         Dictionary with keys: "predictions", "targets"
#     """
#     model.eval()
#     all_targets = []
#     all_preds = []
    
#     with torch.no_grad():
#         for batch in test_loader:
#             inputs = batch["mel"].to(device)
#             targets = batch["label"].to(device)
            
#             logits = model(inputs)
#             preds = logits.argmax(dim=1)
            
#             all_targets.append(targets.cpu().numpy())
#             all_preds.append(preds.cpu().numpy())
    
#     return {
#         "predictions": np.concatenate(all_preds),
#         "targets": np.concatenate(all_targets),
#     }

