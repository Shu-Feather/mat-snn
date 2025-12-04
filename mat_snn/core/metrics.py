"""
Metrics for analyzing spiking neural network activity.
Implements Lv (local variation) and other statistics matching C++ code.
"""

import torch
from torch import Tensor
import numpy as np
from typing import Optional, Tuple, List


def compute_firing_rate(
    spikes: Tensor,
    dt: float = 0.1,
    discard_steps: int = 0,
) -> Tensor:
    """
    Compute firing rate for each neuron.
    
    Args:
        spikes: [T, batch_size, N] or [T, N] spike tensor
        dt: Time step in ms
        discard_steps: Number of initial steps to discard
    
    Returns:
        rates: [batch_size, N] or [N] firing rates in Hz
    """
    if discard_steps > 0:
        spikes = spikes[discard_steps:]
    
    T = spikes.shape[0]
    total_time_ms = T * dt
    total_time_s = total_time_ms / 1000.0
    
    # Sum spikes over time
    spike_counts = spikes.sum(dim=0)  # [B, N] or [N]
    
    # Convert to Hz
    rates = spike_counts / total_time_s
    
    return rates


def compute_lv(
    spike_times: List[np.ndarray],
    discard_time: float = 0.0,
) -> np.ndarray:
    """
    Compute local variation (Lv) for each neuron.
    
    Lv measures irregularity of spike trains:
    Lv = (3/(n-1)) * Σ[(ISI_{i+1} - ISI_i)/(ISI_{i+1} + ISI_i)]^2
    
    Args:
        spike_times: List of length N, each element is array of spike times (ms)
                    for that neuron
        discard_time: Discard spikes before this time (ms)
    
    Returns:
        lv: [N] array of Lv values
    """
    N = len(spike_times)
    lv = np.zeros(N)
    
    for i in range(N):
        times = spike_times[i]
        
        # Discard early spikes
        times = times[times >= discard_time]
        
        if len(times) < 3:
            lv[i] = np.nan
            continue
        
        # Compute inter-spike intervals
        isi = np.diff(times)
        
        if len(isi) < 2:
            lv[i] = np.nan
            continue
        
        # Compute Lv
        isi_pre = isi[:-1]
        isi_post = isi[1:]
        
        lv_sum = np.sum(
            ((isi_post - isi_pre) / (isi_post + isi_pre)) ** 2
        )
        
        lv[i] = 3.0 * lv_sum / (len(isi) - 1)
    
    return lv


def spikes_to_times(
    spikes: Tensor,
    dt: float = 0.1,
) -> List[np.ndarray]:
    """
    Convert spike tensor to list of spike times.
    
    Args:
        spikes: [T, N] spike tensor (single batch)
        dt: Time step in ms
    
    Returns:
        spike_times: List of length N, each element is array of spike times
    """
    T, N = spikes.shape
    spike_times = []
    
    spikes_np = spikes.cpu().numpy()
    
    for i in range(N):
        times_idx = np.where(spikes_np[:, i] > 0.5)[0]
        times = times_idx * dt
        spike_times.append(times)
    
    return spike_times


def compute_cv(
    spike_times: List[np.ndarray],
    discard_time: float = 0.0,
) -> np.ndarray:
    """
    Compute coefficient of variation (CV) of ISI.
    
    CV = std(ISI) / mean(ISI)
    
    Args:
        spike_times: List of spike time arrays
        discard_time: Discard spikes before this time (ms)
    
    Returns:
        cv: [N] array of CV values
    """
    N = len(spike_times)
    cv = np.zeros(N)
    
    for i in range(N):
        times = spike_times[i]
        times = times[times >= discard_time]
        
        if len(times) < 2:
            cv[i] = np.nan
            continue
        
        isi = np.diff(times)
        
        if len(isi) == 0:
            cv[i] = np.nan
        else:
            cv[i] = np.std(isi) / np.mean(isi) if np.mean(isi) > 0 else np.nan
    
    return cv


def compute_correlation(
    spikes: Tensor,
    pairs: Optional[List[Tuple[int, int]]] = None,
    tau_max_ms: float = 50.0,
    dt: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute cross-correlation between neuron pairs.
    
    Args:
        spikes: [T, N] spike tensor
        pairs: List of (i, j) neuron pairs. If None, compute for all pairs.
        tau_max_ms: Maximum time lag in ms
        dt: Time step in ms
    
    Returns:
        lags: Array of time lags in ms
        correlations: [n_pairs, len(lags)] array of correlation values
    """
    T, N = spikes.shape
    tau_max_steps = int(tau_max_ms / dt)
    
    lags_steps = np.arange(-tau_max_steps, tau_max_steps + 1)
    lags = lags_steps * dt
    
    if pairs is None:
        # All pairs (could be memory intensive)
        pairs = [(i, j) for i in range(N) for j in range(i+1, N)]
    
    n_pairs = len(pairs)
    correlations = np.zeros((n_pairs, len(lags)))
    
    spikes_np = spikes.cpu().numpy()
    
    for p_idx, (i, j) in enumerate(pairs):
        s_i = spikes_np[:, i]
        s_j = spikes_np[:, j]
        
        # Compute cross-correlation using numpy
        corr = np.correlate(s_i, s_j, mode='full')
        
        # Extract relevant lags
        center = len(corr) // 2
        corr_slice = corr[center - tau_max_steps : center + tau_max_steps + 1]
        
        # Normalize
        norm = np.sqrt(np.sum(s_i**2) * np.sum(s_j**2))
        if norm > 0:
            corr_slice = corr_slice / norm
        
        correlations[p_idx] = corr_slice
    
    return lags, correlations


def compute_population_rate(
    spikes: Tensor,
    dt: float = 0.1,
    bin_size_ms: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute population firing rate over time.
    
    Args:
        spikes: [T, N] spike tensor
        dt: Time step in ms
        bin_size_ms: Bin size for averaging in ms
    
    Returns:
        time: Time points in ms
        pop_rate: Population rate in Hz
    """
    T, N = spikes.shape
    bin_size_steps = int(bin_size_ms / dt)
    
    spikes_np = spikes.cpu().numpy()
    
    # Sum over neurons
    total_spikes = spikes_np.sum(axis=1)  # [T]
    
    # Bin
    n_bins = T // bin_size_steps
    if n_bins == 0:
        n_bins = 1
        bin_size_steps = T
    
    binned_spikes = np.zeros(n_bins)
    for b in range(n_bins):
        start = b * bin_size_steps
        end = min((b + 1) * bin_size_steps, T)
        binned_spikes[b] = total_spikes[start:end].sum()
    
    # Convert to rate (Hz)
    bin_time_s = bin_size_steps * dt / 1000.0
    pop_rate = binned_spikes / (N * bin_time_s)
    
    # Time points (center of bins)
    time = (np.arange(n_bins) + 0.5) * bin_size_steps * dt
    
    return time, pop_rate