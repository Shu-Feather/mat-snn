"""
Dataset generators for training MAT-SNN.
"""

import torch
from torch import Tensor
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, Optional, Callable


class RandomRateDataset(Dataset):
    """
    Random rate-based regression/classification dataset.
    
    Task: Map input firing rates to target output rates.
    """
    
    def __init__(
        self,
        n_samples: int = 1000,
        n_inputs: int = 20,
        n_outputs: int = 10,
        rate_range: Tuple[float, float] = (0.0, 50.0),
        task_type: str = 'regression',  # 'regression' or 'classification'
        n_classes: Optional[int] = None,
        seed: int = 42,
    ):
        """
        Args:
            n_samples: Number of samples
            n_inputs: Input dimension
            n_outputs: Output dimension
            rate_range: (min_rate, max_rate) in Hz
            task_type: 'regression' or 'classification'
            n_classes: Number of classes (for classification)
            seed: Random seed
        """
        super().__init__()
        
        self.n_samples = n_samples
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.rate_range = rate_range
        self.task_type = task_type
        self.n_classes = n_classes or n_outputs
        
        # Set random seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # Generate data
        self._generate_data()
    
    def _generate_data(self):
        """Generate synthetic data."""
        min_rate, max_rate = self.rate_range
        
        # Input rates
        self.X = torch.rand(self.n_samples, self.n_inputs) * (max_rate - min_rate) + min_rate
        
        if self.task_type == 'regression':
            # Create random linear mapping
            W_true = torch.randn(self.n_outputs, self.n_inputs) * 0.5
            self.y = torch.matmul(self.X, W_true.T)
            self.y = torch.clamp(self.y, min_rate, max_rate)
            
        elif self.task_type == 'classification':
            # Create random clusters
            # Simple rule: assign class based on sum of first few inputs
            n_features_per_class = max(1, self.n_inputs // self.n_classes)
            
            feature_sums = torch.zeros(self.n_samples, self.n_classes)
            for c in range(self.n_classes):
                start_idx = c * n_features_per_class
                end_idx = min((c + 1) * n_features_per_class, self.n_inputs)
                feature_sums[:, c] = self.X[:, start_idx:end_idx].sum(dim=1)
            
            self.y = feature_sums.argmax(dim=1)  # Class labels
            
        else:
            raise ValueError(f"Unknown task_type: {self.task_type}")
    
    def __len__(self) -> int:
        return self.n_samples
    
    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        return self.X[idx], self.y[idx]


class TemporalPatternDataset(Dataset):
    """
    Temporal pattern recognition dataset.
    
    Task: Recognize temporal spike patterns.
    """
    
    def __init__(
        self,
        n_samples: int = 1000,
        n_inputs: int = 10,
        pattern_length: int = 50,
        n_patterns: int = 5,
        noise_prob: float = 0.1,
        seed: int = 42,
    ):
        """
        Args:
            n_samples: Number of samples
            n_inputs: Number of input channels
            pattern_length: Length of each pattern (time steps)
            n_patterns: Number of distinct patterns (classes)
            noise_prob: Probability of noise spikes
            seed: Random seed
        """
        super().__init__()
        
        self.n_samples = n_samples
        self.n_inputs = n_inputs
        self.pattern_length = pattern_length
        self.n_patterns = n_patterns
        self.noise_prob = noise_prob
        
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        self._generate_patterns()
        self._generate_data()
    
    def _generate_patterns(self):
        """Generate template patterns."""
        self.patterns = []
        
        for p in range(self.n_patterns):
            # Each pattern: [pattern_length, n_inputs]
            pattern = torch.zeros(self.pattern_length, self.n_inputs)
            
            # Create sparse spike pattern
            n_spikes = int(self.pattern_length * self.n_inputs * 0.1)  # 10% density
            
            for _ in range(n_spikes):
                t = np.random.randint(0, self.pattern_length)
                i = np.random.randint(0, self.n_inputs)
                pattern[t, i] = 1.0
            
            self.patterns.append(pattern)
    
    def _generate_data(self):
        """Generate dataset from patterns."""
        self.X = []
        self.y = []
        
        for _ in range(self.n_samples):
            # Random pattern
            pattern_idx = np.random.randint(0, self.n_patterns)
            pattern = self.patterns[pattern_idx].clone()
            
            # Add noise
            noise = (torch.rand_like(pattern) < self.noise_prob).float()
            pattern = torch.clamp(pattern + noise, 0, 1)
            
            self.X.append(pattern)
            self.y.append(pattern_idx)
        
        self.X = torch.stack(self.X)  # [n_samples, pattern_length, n_inputs]
        self.y = torch.tensor(self.y, dtype=torch.long)
    
    def __len__(self) -> int:
        return self.n_samples
    
    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        return self.X[idx], self.y[idx]


class MemoryTaskDataset(Dataset):
    """
    Working memory task dataset.
    
    Task: Remember input presented early in trial, respond at end.
    """
    
    def __init__(
        self,
        n_samples: int = 1000,
        n_inputs: int = 8,
        cue_duration: int = 20,
        delay_duration: int = 100,
        n_classes: int = 8,
        seed: int = 42,
    ):
        """
        Args:
            n_samples: Number of samples
            n_inputs: Number of input channels
            cue_duration: Duration of cue presentation (time steps)
            delay_duration: Duration of delay period (time steps)
            n_classes: Number of possible cues
            seed: Random seed
        """
        super().__init__()
        
        self.n_samples = n_samples
        self.n_inputs = n_inputs
        self.cue_duration = cue_duration
        self.delay_duration = delay_duration
        self.n_classes = n_classes
        self.total_duration = cue_duration + delay_duration
        
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        self._generate_data()
    
    def _generate_data(self):
        """Generate memory task trials."""
        self.X = torch.zeros(self.n_samples, self.total_duration, self.n_inputs)
        self.y = torch.zeros(self.n_samples, dtype=torch.long)
        
        for i in range(self.n_samples):
            # Random cue
            cue_idx = np.random.randint(0, self.n_classes)
            self.y[i] = cue_idx
            
            # Present cue (one-hot encoding)
            if cue_idx < self.n_inputs:
                self.X[i, :self.cue_duration, cue_idx] = 1.0
            
            # Add some noise during delay
            noise = (torch.rand(self.delay_duration, self.n_inputs) < 0.05).float()
            self.X[i, self.cue_duration:, :] = noise
    
    def __len__(self) -> int:
        return self.n_samples
    
    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        return self.X[idx], self.y[idx]


def get_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """
    Create DataLoader for a dataset.
    
    Args:
        dataset: Dataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of worker processes
    
    Returns:
        DataLoader
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )