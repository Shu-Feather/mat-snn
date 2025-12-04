"""
Training loops and utilities.
"""

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from typing import Optional, Callable, Dict
from tqdm import tqdm
import numpy as np


def train_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable,
    device: torch.device,
    T_steps: int = 100,
    discard_steps: int = 20,
    grad_clip: Optional[float] = 1.0,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Train for one epoch.
    
    Args:
        model: Model to train (must have forward(X, T_steps) -> spikes)
        dataloader: Training data loader
        optimizer: Optimizer
        loss_fn: Loss function
        device: Device
        T_steps: Number of simulation steps
        discard_steps: Steps to discard for loss computation
        grad_clip: Gradient clipping max norm (None to disable)
        verbose: Show progress bar
    
    Returns:
        Dictionary of metrics
    """
    model.train()
    
    total_loss = 0.0
    n_batches = 0
    
    iterator = tqdm(dataloader, desc="Training") if verbose else dataloader
    
    for batch_idx, (X, y) in enumerate(iterator):
        X = X.to(device)
        y = y.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        output = model(X, T_steps=T_steps)
        
        # Compute loss
        if isinstance(output, tuple):
            # Model returns (spikes, other_outputs)
            spikes = output[0]
            loss = loss_fn(spikes, y, discard_steps=discard_steps)
        else:
            # Direct output
            loss = loss_fn(output, y)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        
        # Update
        optimizer.step()
        
        # Track metrics
        total_loss += loss.item()
        n_batches += 1
        
        if verbose:
            iterator.set_postfix({'loss': loss.item()})
            
    # Compute average metrics
    metrics = {
        'loss': total_loss / n_batches,
    }
    
    return metrics


def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    loss_fn: Callable,
    device: torch.device,
    T_steps: int = 100,
    discard_steps: int = 20,
    compute_accuracy: bool = False,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Evaluate model on dataset.
    
    Args:
        model: Model to evaluate
        dataloader: Evaluation data loader
        loss_fn: Loss function
        device: Device
        T_steps: Number of simulation steps
        discard_steps: Steps to discard
        compute_accuracy: Whether to compute classification accuracy
        verbose: Show progress bar
    
    Returns:
        Dictionary of metrics
    """
    model.eval()
    
    total_loss = 0.0
    n_batches = 0
    correct = 0
    total = 0
    
    iterator = tqdm(dataloader, desc="Evaluating") if verbose else dataloader
    
    with torch.no_grad():
        for X, y in iterator:
            X = X.to(device)
            y = y.to(device)
            
            # Forward pass
            output = model(X, T_steps=T_steps)
            
            # Compute loss
            if isinstance(output, tuple):
                spikes = output[0]
                loss = loss_fn(spikes, y, discard_steps=discard_steps)
            else:
                loss = loss_fn(output, y)
            
            total_loss += loss.item()
            n_batches += 1
            
            # Compute accuracy if classification task
            if compute_accuracy:
                if isinstance(output, tuple) and len(output) > 1:
                    logits = output[1]  # Model returns (spikes, logits)
                else:
                    # Assume output is logits
                    logits = output
                
                if logits.dim() == 2 and logits.shape[1] > 1:
                    pred = logits.argmax(dim=1)
                    correct += (pred == y).sum().item()
                    total += y.shape[0]
    
    # Compute metrics
    metrics = {
        'loss': total_loss / n_batches,
    }
    
    if compute_accuracy and total > 0:
        metrics['accuracy'] = correct / total
    
    return metrics


def train_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable,
    device: torch.device,
    n_epochs: int = 100,
    T_steps: int = 100,
    discard_steps: int = 20,
    grad_clip: Optional[float] = 1.0,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    early_stopping_patience: Optional[int] = None,
    checkpoint_path: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, list]:
    """
    Full training loop with validation and checkpointing.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader (optional)
        optimizer: Optimizer
        loss_fn: Loss function
        device: Device
        n_epochs: Number of epochs
        T_steps: Simulation steps
        discard_steps: Steps to discard
        grad_clip: Gradient clipping
        scheduler: Learning rate scheduler (optional)
        early_stopping_patience: Epochs to wait before early stopping (None = disabled)
        checkpoint_path: Path to save best model (optional)
        verbose: Print progress
    
    Returns:
        Dictionary of training history
    """
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': [],
    }
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(n_epochs):
        if verbose:
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{n_epochs}")
            print(f"{'='*60}")
        
        # Train
        train_metrics = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            T_steps=T_steps,
            discard_steps=discard_steps,
            grad_clip=grad_clip,
            verbose=verbose,
        )
        
        history['train_loss'].append(train_metrics['loss'])
        
        # Validate
        if val_loader is not None:
            val_metrics = evaluate(
                model=model,
                dataloader=val_loader,
                loss_fn=loss_fn,
                device=device,
                T_steps=T_steps,
                discard_steps=discard_steps,
                compute_accuracy=True,
                verbose=verbose,
            )
            
            history['val_loss'].append(val_metrics['loss'])
            if 'accuracy' in val_metrics:
                history['val_accuracy'].append(val_metrics['accuracy'])
            
            if verbose:
                print(f"\nTrain Loss: {train_metrics['loss']:.4f}")
                print(f"Val Loss: {val_metrics['loss']:.4f}")
                if 'accuracy' in val_metrics:
                    print(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
            
            # Checkpointing
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                patience_counter = 0
                
                if checkpoint_path is not None:
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': best_val_loss,
                    }, checkpoint_path)
                    if verbose:
                        print(f"Saved checkpoint to {checkpoint_path}")
            else:
                patience_counter += 1
            
            # Early stopping
            if early_stopping_patience is not None:
                if patience_counter >= early_stopping_patience:
                    if verbose:
                        print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                    break
        else:
            if verbose:
                print(f"\nTrain Loss: {train_metrics['loss']:.4f}")
        
        # Learning rate scheduling
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics['loss'] if val_loader else train_metrics['loss'])
            else:
                scheduler.step()
            
            if verbose:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"Learning Rate: {current_lr:.6f}")
    
    if verbose:
        print(f"\n{'='*60}")
        print("Training completed!")
        print(f"{'='*60}")
    
    return history


class EarlyStopping:
    """
    Early stopping handler.
    """
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        """
        Args:
            patience: Number of epochs to wait
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
    
    def __call__(self, val_loss: float) -> bool:
        """
        Check if should stop.
        
        Returns:
            True if should stop, False otherwise
        """
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        
        return self.early_stop