"""
Input encoding schemes for MAT-SNN.
"""

import torch
from torch import Tensor
from typing import Optional


def poisson_encode(
    rates: Tensor,
    T: int,
    dt: float = 0.1,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """
    Poisson spike encoding.
    
    Args:
        rates: Target firing rates in Hz, shape [batch_size, N_in] or [N_in]
        T: Number of time steps
        dt: Time step in ms
        generator: Random generator
    
    Returns:
        spikes: [T, batch_size, N_in] or [T, N_in] spike tensor
    """
    # Convert rate (Hz) to probability per time step
    # P(spike in dt) = rate * dt / 1000
    prob = rates * dt / 1000.0
    prob = torch.clamp(prob, 0, 1)
    
    # Generate Poisson spikes
    if rates.dim() == 1:
        # [N_in] -> [T, N_in]
        prob_expanded = prob.unsqueeze(0).expand(T, -1)
    else:
        # [B, N_in] -> [T, B, N_in]
        prob_expanded = prob.unsqueeze(0).expand(T, *prob.shape)
    
    spikes = torch.rand(
        prob_expanded.shape,
        device=rates.device,
        dtype=rates.dtype,
        generator=generator
    ) < prob_expanded
    
    return spikes.to(rates.dtype)


def rate_encode(
    values: Tensor,
    T: int,
    max_rate: float = 100.0,
    dt: float = 0.1,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """
    Rate encoding: scale input values to firing rates.
    
    Args:
        values: Input values in [0, 1], shape [batch_size, N_in] or [N_in]
        T: Number of time steps
        max_rate: Maximum firing rate in Hz
        dt: Time step in ms
        generator: Random generator
    
    Returns:
        spikes: [T, batch_size, N_in] or [T, N_in] spike tensor
    """
    rates = values * max_rate
    return poisson_encode(rates, T, dt, generator)


def temporal_encode(
    values: Tensor,
    T: int,
    t_min: float = 0.0,
    t_max: float = None,
) -> Tensor:
    """
    Temporal encoding: encode values as spike timing.
    
    Args:
        values: Input values in [0, 1], shape [batch_size, N_in] or [N_in]
        T: Number of time steps
        t_min: Earliest spike time (time step)
        t_max: Latest spike time (time step), defaults to T-1
    
    Returns:
        spikes: [T, batch_size, N_in] or [T, N_in] spike tensor
    """
    if t_max is None:
        t_max = T - 1
    
    # Map values to spike times
    spike_times = (values * (t_max - t_min) + t_min).long()
    spike_times = torch.clamp(spike_times, 0, T - 1)
    
    # Create spike tensor
    if values.dim() == 1:
        spikes = torch.zeros(T, values.shape[0], device=values.device, dtype=values.dtype)
        for i in range(values.shape[0]):
            spikes[spike_times[i], i] = 1.0
    else:
        B, N = values.shape
        spikes = torch.zeros(T, B, N, device=values.device, dtype=values.dtype)
        for b in range(B):
            for i in range(N):
                spikes[spike_times[b, i], b, i] = 1.0
    
    return spikes


def constant_current(
    amplitude: Tensor,
    T: int,
    noise_std: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """
    Constant current input with optional noise.
    
    Args:
        amplitude: Current amplitude, shape [batch_size, N] or [N]
        T: Number of time steps
        noise_std: Standard deviation of additive Gaussian noise
        generator: Random generator
    
    Returns:
        currents: [T, batch_size, N] or [T, N] current tensor
    """
    if amplitude.dim() == 1:
        shape = (T, amplitude.shape[0])
    else:
        shape = (T, *amplitude.shape)
    
    currents = amplitude.unsqueeze(0).expand(shape).clone()
    
    if noise_std > 0:
        noise = torch.randn(
            shape,
            device=amplitude.device,
            dtype=amplitude.dtype,
            generator=generator
        ) * noise_std
        currents = currents + noise
    
    return currents