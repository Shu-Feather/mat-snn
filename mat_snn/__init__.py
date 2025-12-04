"""
MAT-SNN: Multi-timescale Adaptive Threshold Spiking Neural Network

A PyTorch implementation of MAT neuron model with recurrent connectivity,
designed for both simulation and gradient-based training.
"""

__version__ = '0.1.0'

from . import core
from .core import *

__all__ = ['core'] + core.__all__