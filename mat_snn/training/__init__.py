"""
Training utilities for MAT-SNN.
"""

from .datasets import (
    RandomRateDataset,
    TemporalPatternDataset,
    MemoryTaskDataset,
    get_dataloader,
)
from .objectives import (
    RateMSELoss,
    PopulationRateLoss,
    SpikeCrossEntropyLoss,
    RegularizationLoss,
    TemporalCoherenceLoss,
    CombinedLoss,
)
from .loops import (
    train_epoch,
    evaluate,
    train_model,
    EarlyStopping,
)

__all__ = [
    # Datasets
    'RandomRateDataset',
    'TemporalPatternDataset',
    'MemoryTaskDataset',
    'get_dataloader',
    
    # Objectives
    'RateMSELoss',
    'PopulationRateLoss',
    'SpikeCrossEntropyLoss',
    'RegularizationLoss',
    'TemporalCoherenceLoss',
    'CombinedLoss',
    
    # Training loops
    'train_epoch',
    'evaluate',
    'train_model',
    'EarlyStopping',
]