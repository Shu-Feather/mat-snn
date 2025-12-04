"""
GPU-optimized simulation with multi-step processing.
"""

import torch
from torch import Tensor
from typing import Optional, Dict
import time

from .recurrent_optimized import MATRecurrentOptimized


def simulate_recurrent_optimized(
    core: MATRecurrentOptimized,
    T_steps: int,
    I_ext_E_seq: Optional[Tensor] = None,
    I_ext_I_seq: Optional[Tensor] = None,
    record_spikes: bool = True,
    record_V: bool = False,
    record_I: bool = False,
    discard_steps: int = 0,
    generator: Optional[torch.Generator] = None,
    training: bool = False,
    verbose: bool = True,
    use_amp: bool = False,  # Automatic Mixed Precision
) -> Dict[str, any]:
    """
    GPU-optimized recurrent network simulation with multi-step mode.
    
    Key optimizations:
    1. Pre-allocate output tensors
    2. Use in-place operations where possible
    3. Optional AMP for faster computation
    4. Efficient memory management
    
    Args:
        core: MATRecurrentOptimized instance
        T_steps: Number of time steps
        I_ext_E_seq: [T, batch_size, N] external excitatory input (optional)
        I_ext_I_seq: [T, batch_size, N] external inhibitory input (optional)
        record_spikes: Record spike trains
        record_V: Record membrane potentials
        record_I: Record synaptic currents
        discard_steps: Initial steps to discard from recordings
        generator: Random generator
        training: Use surrogate gradients
        verbose: Print progress
        use_amp: Use automatic mixed precision
    
    Returns:
        Dictionary with simulation results
    """
    batch_size = core.batch_size
    N = core.N
    dt = core.neuron.dt
    device = core.device
    
    # Pre-allocate tensors for recording
    if record_spikes:
        spikes_all = torch.zeros(T_steps, batch_size, N, 
                                 dtype=core.dtype, device=device)
    else:
        spikes_all = None
    
    if record_V:
        V_all = torch.zeros(T_steps, batch_size, N,
                           dtype=core.dtype, device=device)
    else:
        V_all = None
    
    if record_I:
        I_E_all = torch.zeros(T_steps, batch_size, N,
                             dtype=core.dtype, device=device)
        I_I_all = torch.zeros(T_steps, batch_size, N,
                             dtype=core.dtype, device=device)
    else:
        I_E_all = None
        I_I_all = None
    
    # Progress tracking
    if verbose:
        print(f"Simulating {T_steps} steps ({T_steps * dt:.1f} ms)...")
        progress_interval = max(1, T_steps // 10)
        start_time = time.time()
    
    # AMP scaler
    if use_amp and device.type == 'cuda':
        scaler = torch.cuda.amp.GradScaler()
    else:
        use_amp = False
    
    # Main simulation loop
    for t in range(T_steps):
        # Get external input for this time step
        I_ext_E_t = I_ext_E_seq[t] if I_ext_E_seq is not None else None
        I_ext_I_t = I_ext_I_seq[t] if I_ext_I_seq is not None else None
        
        # Forward pass (with optional AMP)
        if use_amp:
            with torch.cuda.amp.autocast():
                spikes = core(
                    I_ext_E=I_ext_E_t,
                    I_ext_I=I_ext_I_t,
                    generator=generator,
                    training=training,
                )
        else:
            spikes = core(
                I_ext_E=I_ext_E_t,
                I_ext_I=I_ext_I_t,
                generator=generator,
                training=training,
            )
        
        # Record data (only after discard period)
        if t >= discard_steps:
            if record_spikes:
                spikes_all[t] = spikes
            
            if record_V:
                V_all[t] = core.neuron.V
            
            if record_I:
                I_E_all[t] = core.neuron.I_E
                I_I_all[t] = core.neuron.I_I
        
        # Progress
        if verbose and (t + 1) % progress_interval == 0:
            elapsed = time.time() - start_time
            steps_per_sec = (t + 1) / elapsed
            eta = (T_steps - t - 1) / steps_per_sec if steps_per_sec > 0 else 0
            print(f"  Step {t+1}/{T_steps} ({(t+1)*dt:.1f} ms) | "
                  f"{steps_per_sec:.1f} steps/s | ETA: {eta:.1f}s")
    
    # Compile results
    results = {
        't_ms': T_steps * dt,
        'dt': dt,
        'T_steps': T_steps,
        'discard_steps': discard_steps,
    }
    
    if record_spikes:
        # Move to CPU and discard initial steps
        spikes_recorded = spikes_all[discard_steps:].cpu()
        results['spikes'] = spikes_recorded
        
        # Compute firing rates
        recording_time_s = (T_steps - discard_steps) * dt / 1000.0
        spike_counts = spikes_recorded.sum(dim=0)  # [batch_size, N]
        results['firing_rates'] = spike_counts / recording_time_s
    
    if record_V:
        results['V'] = V_all[discard_steps:].cpu()
    
    if record_I:
        results['I_E'] = I_E_all[discard_steps:].cpu()
        results['I_I'] = I_I_all[discard_steps:].cpu()
    
    if verbose:
        elapsed = time.time() - start_time
        print(f"Simulation complete in {elapsed:.2f}s")
        print(f"Speed: {T_steps / elapsed:.1f} steps/s")
        
        if record_spikes:
            mean_rate = results['firing_rates'].mean().item()
            print(f"Mean firing rate: {mean_rate:.2f} Hz")
    
    return results


def simulate_recurrent_multi_step(
    core: MATRecurrentOptimized,
    T_steps: int,
    I_ext_E_seq: Optional[Tensor] = None,
    I_ext_I_seq: Optional[Tensor] = None,
    chunk_size: int = 1000,
    **kwargs
) -> Dict[str, any]:
    """
    Simulate in chunks to manage memory for very long simulations.
    
    Args:
        core: MATRecurrentOptimized instance
        T_steps: Total number of time steps
        I_ext_E_seq: External input sequence
        I_ext_I_seq: External input sequence
        chunk_size: Process this many steps at a time
        **kwargs: Additional arguments for simulate_recurrent_optimized
    
    Returns:
        Combined results from all chunks
    """
    n_chunks = (T_steps + chunk_size - 1) // chunk_size
    
    all_results = []
    
    for chunk_idx in range(n_chunks):
        start_t = chunk_idx * chunk_size
        end_t = min((chunk_idx + 1) * chunk_size, T_steps)
        chunk_steps = end_t - start_t
        
        # Extract chunk inputs
        if I_ext_E_seq is not None:
            I_ext_E_chunk = I_ext_E_seq[start_t:end_t]
        else:
            I_ext_E_chunk = None
        
        if I_ext_I_seq is not None:
            I_ext_I_chunk = I_ext_I_seq[start_t:end_t]
        else:
            I_ext_I_chunk = None
        
        # Simulate chunk
        chunk_results = simulate_recurrent_optimized(
            core=core,
            T_steps=chunk_steps,
            I_ext_E_seq=I_ext_E_chunk,
            I_ext_I_seq=I_ext_I_chunk,
            discard_steps=0,  # No discard for chunks
            **kwargs
        )
        
        all_results.append(chunk_results)
    
    # Combine results
    combined = {
        't_ms': T_steps * core.neuron.dt,
        'dt': core.neuron.dt,
        'T_steps': T_steps,
    }
    
    if 'spikes' in all_results[0]:
        combined['spikes'] = torch.cat([r['spikes'] for r in all_results], dim=0)
        combined['firing_rates'] = all_results[-1]['firing_rates']
    
    if 'V' in all_results[0]:
        combined['V'] = torch.cat([r['V'] for r in all_results], dim=0)
    
    if 'I_E' in all_results[0]:
        combined['I_E'] = torch.cat([r['I_E'] for r in all_results], dim=0)
        combined['I_I'] = torch.cat([r['I_I'] for r in all_results], dim=0)
    
    return combined