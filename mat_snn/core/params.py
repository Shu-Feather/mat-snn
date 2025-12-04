"""
Parameter definitions for MAT neuron model.
All parameters match the C++ implementation exactly.
"""

from dataclasses import dataclass, field
from typing import Sequence, Optional
import torch


@dataclass
class MATNeuronParams:
    """
    Parameters for MAT (Multi-timescale Adaptive Threshold) neuron.
    
    All units:
    - Time: ms
    - Voltage: mV
    - Current: nA (or arbitrary units)
    - Resistance: MΩ
    """
    # Membrane parameters
    tau_m_exc: float = 20.0          # Excitatory membrane time constant (ms)
    tau_m_inh: float = 10.0          # Inhibitory membrane time constant (ms)
    E_L: float = -70.0               # Leak potential (mV)
    R_m: float = 10.0                # Membrane resistance (MΩ)
    v_reset: Optional[float] = None  # Reset voltage (if None, no reset, just refractory)
    t_ref: float = 1.0               # Refractory period (ms)
    
    # Membrane voltage noise
    sigma_V: float = 0.5             # Voltage noise strength (mV/√ms)
    
    # Synaptic time constants
    tau_E: float = 1.0               # Excitatory synaptic time constant (ms)
    tau_I: float = 2.0               # Inhibitory synaptic time constant (ms)
    
    # Background current (Ornstein-Uhlenbeck process)
    tau_bg: float = 2.0              # Background current time constant (ms)
    I_ext_exc: float = 1.2           # Mean external current for excitatory (nA)
    I_ext_inh: float = 1.0           # Mean external current for inhibitory (nA)
    sigma_I_exc: float = 0.3         # Background noise for excitatory (nA)
    sigma_I_inh: float = 0.25        # Background noise for inhibitory (nA)
    
    # MAT threshold parameters
    mat_tau: Sequence[float] = field(default_factory=lambda: [10.0, 200.0])
    # mat_tau[0] = 10 ms (fast adaptation)
    # mat_tau[1] = 200 ms (slow adaptation)
    
    mat_A_exc: Sequence[float] = field(default_factory=lambda: [1.5, 0.5])
    # mat_A_exc[0] ~ N(1.5, 0.25^2) in practice (randomized per neuron)
    # mat_A_exc[1] = 0.5
    
    mat_A_inh: Sequence[float] = field(default_factory=lambda: [3.0, 0.0])
    # mat_A_inh[0] = 3.0
    # mat_A_inh[1] = 0.0 (no slow adaptation)
    
    omega_exc: float = -55.0         # Base threshold for excitatory (mV)
    omega_inh: float = -57.0         # Base threshold for inhibitory (mV)
    
    # Simulation
    dt: float = 0.1                  # Time step (ms)
    
    def __post_init__(self):
        """Validate parameters."""
        assert self.tau_m_exc > 0, "tau_m_exc must be positive"
        assert self.tau_m_inh > 0, "tau_m_inh must be positive"
        assert self.R_m > 0, "R_m must be positive"
        assert self.t_ref >= 0, "t_ref must be non-negative"
        assert self.dt > 0, "dt must be positive"
        assert len(self.mat_tau) == len(self.mat_A_exc) == len(self.mat_A_inh), \
            "mat_tau, mat_A_exc, mat_A_inh must have same length"
        
        # Convert sequences to tuples (immutable)
        self.mat_tau = tuple(self.mat_tau)
        self.mat_A_exc = tuple(self.mat_A_exc)
        self.mat_A_inh = tuple(self.mat_A_inh)


@dataclass
class RecurrentParams:
    """
    Parameters for recurrent network connectivity.
    """
    # Network size
    N_e: int = 200                   # Number of excitatory neurons
    N_i: int = 50                    # Number of inhibitory neurons
    
    # Connection probabilities
    p_EE: float = 0.125              # E -> E
    p_EI: float = 0.125              # E -> I
    p_IE: float = 0.25               # I -> E
    p_II: float = 0.25               # I -> I
    
    # Weight distributions
    # Excitatory: log-normal
    W_E_mu: float = -1.0             # Log-normal μ parameter
    W_E_sigma: float = 0.5           # Log-normal σ parameter
    
    # Inhibitory: normal (truncated to positive)
    W_I_mu: float = 0.5              # Normal μ parameter
    W_I_sigma: float = 0.1           # Normal σ parameter
    
    # Synaptic delays (ms)
    delay_E_min: float = 3.0         # Excitatory min delay
    delay_E_max: float = 5.0         # Excitatory max delay
    delay_I_min: float = 2.0         # Inhibitory min delay
    delay_I_max: float = 4.0         # Inhibitory max delay
    
    # Global recurrent strength
    r_E: float = 1.0                 # Excitatory feedback strength
    r_I: float = 1.0                 # Inhibitory feedback strength
    
    # Maximum delay (for ring buffer allocation)
    max_delay_ms: float = 10.0       # Must be >= max(delay_E_max, delay_I_max)
    
    def __post_init__(self):
        """Validate parameters."""
        assert self.N_e > 0 and self.N_i > 0
        assert 0 <= self.p_EE <= 1 and 0 <= self.p_EI <= 1
        assert 0 <= self.p_IE <= 1 and 0 <= self.p_II <= 1
        assert self.W_E_sigma > 0 and self.W_I_sigma > 0
        assert self.delay_E_max >= self.delay_E_min >= 0
        assert self.delay_I_max >= self.delay_I_min >= 0
        assert self.max_delay_ms >= max(self.delay_E_max, self.delay_I_max)
        assert self.r_E >= 0 and self.r_I >= 0
    
    @property
    def N(self) -> int:
        """Total number of neurons."""
        return self.N_e + self.N_i


def get_default_params() -> tuple[MATNeuronParams, RecurrentParams]:
    """
    Get default parameters matching the C++ implementation.
    
    Returns:
        (neuron_params, recurrent_params)
    """
    return MATNeuronParams(), RecurrentParams()