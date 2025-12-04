"""
High-level simulation interface for MAT-SNN.
"""

import torch
from torch import Tensor
from typing import Optional, Dict, Tuple
import numpy as np

from .recurrent import MATRecurrentCore
from .metrics import compute_firing_rate, spikes_to_times, compute_lv


def simulate_recurrent(
    core: MATRecurrentCore,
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
) -> Dict[str, any]:
    """
    Run recurrent network simulation.
    
    Args:
        core: MATRecurrentCore instance (must have reset_state called)
        T_steps: Number of time steps
        I_ext_E_seq: External excitatory input [T, batch_size, N] (optional)
        I_ext_I_seq: External inhibitory input [T, batch_size, N] (optional)
        record_spikes: Record spike trains
        record_V: Record membrane potentials
        record_I: Record synaptic currents
        discard_steps: Number of initial steps to discard from recordings
        generator: Random generator
        training: If True, use surrogate gradients
        verbose: Print progress
    
    Returns:
        Dictionary containing:
            'spikes': [T, batch_size, N] or None
            'V': [T, batch_size, N] or None
            'I_E': [T, batch_size, N] or None
            'I_I': [T, batch_size, N] or None
            'firing_rates': [batch_size, N] (computed from spikes if recorded)
            't_ms': Total simulation time in ms
    """
    batch_size = core.batch_size
    N = core.N
    dt = core.neuron.p.dt
    
    # Initialize storage
    spikes_list = [] if record_spikes else None
    V_list = [] if record_V else None
    I_E_list = [] if record_I else None
    I_I_list = [] if record_I else None
    
    # Progress tracking
    if verbose:
        print(f"Simulating {T_steps} steps ({T_steps * dt:.1f} ms)...")
        progress_interval = max(1, T_steps // 10)
    
    # Main simulation loop
    for t in range(T_steps):
        # Get external input for this time step
        I_ext_E_t = I_ext_E_seq[t] if I_ext_E_seq is not None else None
        I_ext_I_t = I_ext_I_seq[t] if I_ext_I_seq is not None else None
        
        # Step network
        spikes = core.step(
            I_ext_E=I_ext_E_t,
            I_ext_I=I_ext_I_t,
            generator=generator,
            training=training,
        )
        
        # Record data (after discard period)
        if t >= discard_steps:
            if record_spikes:
                spikes_list.append(spikes.detach().cpu())
            if record_V:
                V_list.append(core.neuron.V.detach().cpu())
            if record_I:
                I_E_list.append(core.neuron.I_E.detach().cpu())
                I_I_list.append(core.neuron.I_I.detach().cpu())
        
        # Progress
        if verbose and (t + 1) % progress_interval == 0:
            print(f"  Step {t+1}/{T_steps} ({(t+1)*dt:.1f} ms)")
    
    # Compile results
    results = {
        't_ms': T_steps * dt,
        'dt': dt,
        'T_steps': T_steps,
        'discard_steps': discard_steps,
    }
    
    if record_spikes:
        spikes_tensor = torch.stack(spikes_list, dim=0)  # [T-discard, B, N]
        results['spikes'] = spikes_tensor
        
        # Compute firing rates
        results['firing_rates'] = compute_firing_rate(
            spikes_tensor, dt=dt, discard_steps=0
        )
    
    if record_V:
        results['V'] = torch.stack(V_list, dim=0)
    
    if record_I:
        results['I_E'] = torch.stack(I_E_list, dim=0)
        results['I_I'] = torch.stack(I_I_list, dim=0)
    
    if verbose:
        print("Simulation complete.")
        if record_spikes:
            mean_rate = results['firing_rates'].mean().item()
            print(f"  Mean firing rate: {mean_rate:.2f} Hz")
    
    return results


def simulate_single_neuron(
    neuron_core,
    T_steps: int,
    I_ext_seq: Tensor,
    is_excitatory: bool = True,
    record_all: bool = True,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, Tensor]:
    """
    Simulate a single isolated neuron.
    
    Args:
        neuron_core: MATNeuronCore instance
        T_steps: Number of time steps
        I_ext_seq: External current sequence [T] or [T, 1]
        is_excitatory: Neuron type
        record_all: Record all state variables
        generator: Random generator
    
    Returns:
        Dictionary with time series of state variables
    """
    device = neuron_core.device
    dtype = neuron_core.dtype
    
    # Ensure input has correct shape
    if I_ext_seq.dim() == 1:
        I_ext_seq = I_ext_seq.unsqueeze(1)  # [T, 1]
    
    # Reset state
    is_exc = torch.tensor([is_excitatory], device=device, dtype=torch.bool)
    neuron_core.reset_state(shape=(1,), is_exc=is_exc, generator=generator)
    
    # Storage
    spikes_list = []
    V_list = []
    theta_list = []
    I_bg_list = []
    u_list = []
    
    # Simulate
    for t in range(T_steps):
        I_ext = I_ext_seq[t].to(device)
        
        # Step (no recurrent input for single neuron)
        I_syn_E = I_ext if is_excitatory else torch.zeros(1, device=device, dtype=dtype)
        I_syn_I = torch.zeros(1, device=device, dtype=dtype)
        
        spikes = neuron_core.step(
            I_syn_E=I_syn_E,
            I_syn_I=I_syn_I,
            is_exc=is_exc,
            r_E=1.0,
            r_I=1.0,
            now=t * neuron_core.p.dt,
            generator=generator,
            training=False,
        )
        
        # Record
        spikes_list.append(spikes.cpu())
        if record_all:
            V_list.append(neuron_core.V.cpu())
            theta_adapt = neuron_core.u.sum(dim=-1)
            omega = neuron_core.p.omega_exc if is_excitatory else neuron_core.p.omega_inh
            theta = omega + theta_adapt
            theta_list.append(theta.cpu())
            I_bg_list.append(neuron_core.I_bg.cpu())
            u_list.append(neuron_core.u.cpu())
    
    # Compile results
    results = {
        'spikes': torch.stack(spikes_list, dim=0).squeeze(-1),  # [T]
        'dt': neuron_core.p.dt,
    }
    
    if record_all:
        results['V'] = torch.stack(V_list, dim=0).squeeze(-1)  # [T]
        results['theta'] = torch.stack(theta_list, dim=0).squeeze(-1)  # [T]
        results['I_bg'] = torch.stack(I_bg_list, dim=0).squeeze(-1)  # [T]
        
        # Stack u and squeeze neuron dimension: [T, 1, K] -> [T, K]
        u_stacked = torch.stack(u_list, dim=0)  # [T, 1, K]
        results['u'] = u_stacked.squeeze(1)  # [T, K]
    
    return results