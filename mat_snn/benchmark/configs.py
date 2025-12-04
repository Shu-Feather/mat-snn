"""
Configuration management for benchmark experiments.
"""

from dataclasses import dataclass, asdict, field
from typing import List, Optional, Dict, Tuple
import json
from pathlib import Path


@dataclass
class NetworkConfig:
    """Network architecture configuration."""
    N_e: int = 200
    N_i: int = 50
    
    # Connection probabilities
    p_EE: float = 0.125
    p_EI: float = 0.125
    p_IE: float = 0.25
    p_II: float = 0.25
    
    # Weight parameters
    W_E_mu: float = -1.0
    W_E_sigma: float = 0.5
    W_I_mu: float = 0.5
    W_I_sigma: float = 0.1
    
    # Delay ranges
    delay_E_range: Tuple[float, float] = (3.0, 5.0)
    delay_I_range: Tuple[float, float] = (2.0, 4.0)
    
    @property
    def N(self) -> int:
        return self.N_e + self.N_i


@dataclass
class BenchmarkConfig:
    """
    Configuration for benchmark parameter sweep.
    """
    # Parameter sweep ranges
    recurrent_scales: List[float]
    missing_fracs: List[float]
    n_repeats: int = 3
    
    # Simulation parameters
    sim_time_ms: float = 10000.0
    discard_time_ms: float = 1000.0
    dt: float = 0.1
    
    # Network configuration
    N_e: int = 200
    N_i: int = 50
    
    # Device
    device: str = 'cuda'
    
    # Output
    output_dir: str = 'benchmark_results'
    save_full_spikes: bool = True
    save_connectivity: bool = True
    
    # Random seed base
    seed_base: int = 42
    
    def __post_init__(self):
        """Validate configuration."""
        assert len(self.recurrent_scales) > 0
        assert len(self.missing_fracs) > 0
        assert all(0 <= f <= 1 for f in self.missing_fracs)
        assert self.n_repeats > 0
        assert self.sim_time_ms > self.discard_time_ms
    
    @property
    def total_simulations(self) -> int:
        """Total number of simulations to run."""
        return len(self.recurrent_scales) * len(self.missing_fracs) * self.n_repeats
    
    @property
    def T_total(self) -> int:
        """Total simulation steps."""
        return int(self.sim_time_ms / self.dt)
    
    @property
    def T_discard(self) -> int:
        """Discard steps."""
        return int(self.discard_time_ms / self.dt)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)
    
    def save(self, path: str):
        """Save configuration to JSON."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'BenchmarkConfig':
        """Load configuration from JSON."""
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return cls(**config_dict)


def get_default_benchmark_config() -> BenchmarkConfig:
    """
    Get default benchmark configuration.
    
    Returns:
        Default BenchmarkConfig
    """
    return BenchmarkConfig(
        recurrent_scales=[0.5, 0.75, 1.0, 1.25, 1.5],
        missing_fracs=[0.0, 0.1, 0.3, 0.5, 0.7, 0.9],
        n_repeats=5,
        sim_time_ms=10000.0,
        discard_time_ms=1000.0,
        output_dir='benchmark_results',
    )


def get_quick_test_config() -> BenchmarkConfig:
    """
    Get quick test configuration (for debugging).
    
    Returns:
        Quick test BenchmarkConfig
    """
    return BenchmarkConfig(
        recurrent_scales=[0.8, 1.0, 1.2],
        missing_fracs=[0.0, 0.5],
        n_repeats=2,
        sim_time_ms=3000.0,
        discard_time_ms=500.0,
        N_e=100,
        N_i=25,
        output_dir='benchmark_quick_test',
    )


def get_large_scale_config() -> BenchmarkConfig:
    """
    Get large-scale benchmark configuration.
    
    Returns:
        Large-scale BenchmarkConfig
    """
    return BenchmarkConfig(
        recurrent_scales=[0.3, 0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.5, 1.7, 2.0],
        missing_fracs=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
        n_repeats=10,
        sim_time_ms=20000.0,
        discard_time_ms=2000.0,
        N_e=500,
        N_i=125,
        output_dir='benchmark_large_scale',
    )