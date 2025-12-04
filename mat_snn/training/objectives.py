"""
Loss functions and objectives for training MAT-SNN.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional


class RateMSELoss(nn.Module):
    """
    Mean squared error on firing rates.
    
    Computes MSE between mean firing rates and target rates.
    """
    
    def __init__(self, dt: float = 0.1):
        """
        Args:
            dt: Time step in ms (for rate conversion)
        """
        super().__init__()
        self.dt = dt
        self.mse = nn.MSELoss()
    
    def forward(
        self,
        spikes: Tensor,
        targets: Tensor,
        discard_steps: int = 0,
    ) -> Tensor:
        """
        Args:
            spikes: [T, B, N] spike tensor
            targets: [B, N] target rates in Hz
            discard_steps: Number of initial steps to discard
        
        Returns:
            Loss scalar
        """
        if discard_steps > 0:
            spikes = spikes[discard_steps:]
        
        # Compute mean firing rates
        T = spikes.shape[0]
        mean_spikes = spikes.mean(dim=0)  # [B, N]
        
        # Convert to Hz
        firing_rates = mean_spikes * (1000.0 / self.dt)
        
        # MSE loss
        loss = self.mse(firing_rates, targets)
        
        return loss


class PopulationRateLoss(nn.Module):
    """
    Loss on population-averaged firing rate.
    """
    
    def __init__(self, dt: float = 0.1):
        super().__init__()
        self.dt = dt
    
    def forward(
        self,
        spikes: Tensor,
        target_rate: float,
        discard_steps: int = 0,
    ) -> Tensor:
        """
        Args:
            spikes: [T, B, N] spike tensor
            target_rate: Target population rate in Hz
            discard_steps: Initial steps to discard
        
        Returns:
            Loss scalar
        """
        if discard_steps > 0:
            spikes = spikes[discard_steps:]
        
        # Population rate: mean over time, neurons, and batch
        pop_rate = spikes.mean() * (1000.0 / self.dt)
        
        # L2 loss
        loss = (pop_rate - target_rate) ** 2
        
        return loss


class SpikeCrossEntropyLoss(nn.Module):
    """
    Cross-entropy loss for spike-based classification.
    
    Applies readout layer to spike trains and computes CE loss.
    """
    
    def __init__(
        self,
        n_neurons: int,
        n_classes: int,
        dt: float = 0.1,
        readout_type: str = 'rate',  # 'rate' or 'last_spike'
    ):
        """
        Args:
            n_neurons: Number of neurons in network
            n_classes: Number of output classes
            dt: Time step
            readout_type: How to decode spikes
        """
        super().__init__()
        self.dt = dt
        self.readout_type = readout_type
        
        # Readout layer
        self.readout = nn.Linear(n_neurons, n_classes)
        self.ce_loss = nn.CrossEntropyLoss()
    
    def forward(
        self,
        spikes: Tensor,
        targets: Tensor,
        discard_steps: int = 0,
    ) -> Tensor:
        """
        Args:
            spikes: [T, B, N] spike tensor
            targets: [B] class labels
            discard_steps: Initial steps to discard
        
        Returns:
            Loss scalar
        """
        if discard_steps > 0:
            spikes = spikes[discard_steps:]
        
        if self.readout_type == 'rate':
            # Use mean firing rate
            features = spikes.mean(dim=0)  # [B, N]
        elif self.readout_type == 'last_spike':
            # Use last time step
            features = spikes[-1]  # [B, N]
        else:
            raise ValueError(f"Unknown readout_type: {self.readout_type}")
        
        # Apply readout
        logits = self.readout(features)  # [B, n_classes]
        
        # Cross-entropy loss
        loss = self.ce_loss(logits, targets)
        
        return loss


class RegularizationLoss(nn.Module):
    """
    Regularization terms for spiking networks.
    """
    
    def __init__(
        self,
        target_rate: Optional[float] = None,
        rate_cost: float = 0.01,
        spike_cost: float = 0.001,
        dt: float = 0.1,
    ):
        """
        Args:
            target_rate: Target firing rate in Hz (if None, no rate regularization)
            rate_cost: Weight for rate regularization
            spike_cost: Weight for spike count regularization
            dt: Time step
        """
        super().__init__()
        self.target_rate = target_rate
        self.rate_cost = rate_cost
        self.spike_cost = spike_cost
        self.dt = dt
    
    def forward(self, spikes: Tensor, discard_steps: int = 0) -> Tensor:
        """
        Args:
            spikes: [T, B, N] spike tensor
            discard_steps: Initial steps to discard
        
        Returns:
            Regularization loss
        """
        if discard_steps > 0:
            spikes = spikes[discard_steps:]
        
        loss = 0.0
        
        # Rate regularization
        if self.target_rate is not None:
            mean_rate = spikes.mean() * (1000.0 / self.dt)
            loss += self.rate_cost * (mean_rate - self.target_rate) ** 2
        
        # Spike count regularization (L1 on spike counts)
        spike_count = spikes.sum() / spikes.shape[1]  # Average over batch
        loss += self.spike_cost * spike_count

        return loss


class TemporalCoherenceLoss(nn.Module):
    """
    Encourage temporal coherence in spike trains.
    
    Penalizes rapid changes in population activity.
    """
    
    def __init__(self, weight: float = 0.01):
        """
        Args:
            weight: Loss weight
        """
        super().__init__()
        self.weight = weight
    
    def forward(self, spikes: Tensor, discard_steps: int = 0) -> Tensor:
        """
        Args:
            spikes: [T, B, N] spike tensor
            discard_steps: Initial steps to discard
        
        Returns:
            Temporal coherence loss
        """
        if discard_steps > 0:
            spikes = spikes[discard_steps:]
        
        # Population activity over time
        pop_activity = spikes.mean(dim=2)  # [T, B]
        
        # Temporal differences
        temporal_diff = pop_activity[1:] - pop_activity[:-1]
        
        # L2 penalty on changes
        loss = self.weight * (temporal_diff ** 2).mean()
        
        return loss


class CombinedLoss(nn.Module):
    """
    Combine multiple loss functions.
    """
    
    def __init__(self, losses: dict):
        """
        Args:
            losses: Dictionary of {name: (loss_fn, weight)}
        """
        super().__init__()
        self.losses = nn.ModuleDict()
        self.weights = {}
        
        for name, (loss_fn, weight) in losses.items():
            self.losses[name] = loss_fn
            self.weights[name] = weight
    
    def forward(self, *args, **kwargs) -> tuple[Tensor, dict]:
        """
        Returns:
            (total_loss, loss_dict)
        """
        total_loss = 0.0
        loss_dict = {}
        
        for name, loss_fn in self.losses.items():
            loss = loss_fn(*args, **kwargs)
            weighted_loss = self.weights[name] * loss
            total_loss = total_loss + weighted_loss
            loss_dict[name] = loss.item()
        
        return total_loss, loss_dict