"""
JIT-compiled and optimized CUDA kernels for critical operations.
"""

import torch
import torch.nn as nn
from torch import Tensor
import math


@torch.jit.script
def fused_lif_step(
    V: Tensor,
    I_syn: Tensor,
    I_bg: Tensor,
    u: Tensor,
    omega: Tensor,
    refrac_count: Tensor,
    tau_m: Tensor,
    E_L: float,
    R_m: float,
    dt: float,
    v_threshold_base: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    JIT-compiled fused neuron update.
    
    Combines:
    1. Membrane potential update
    2. Threshold computation
    3. Spike generation
    
    Args:
        V: [B, N] membrane potential
        I_syn: [B, N] synaptic current
        I_bg: [B, N] background current
        u: [B, N, K] adaptation variables
        omega: [N] base threshold
        refrac_count: [B, N] refractory counter
        tau_m: [N] membrane time constant
        E_L: Leak potential
        R_m: Membrane resistance
        dt: Time step
        v_threshold_base: Base threshold (not used if omega provided)
    
    Returns:
        V_next: Updated membrane potential
        spikes: Binary spike tensor
        theta: Threshold values
    """
    # Check refractory
    in_refrac = refrac_count > 0
    
    # Total current (mask synaptic during refractory)
    I_tot = torch.where(in_refrac, I_bg, I_bg + I_syn)
    
    # Update membrane potential
    dt_over_tau_m = dt / tau_m
    dV = (-(V - E_L) + R_m * I_tot) * dt_over_tau_m
    V_next = V + dV
    
    # Compute threshold
    theta_adapt = u.sum(dim=-1)  # [B, N]
    theta = omega + theta_adapt
    
    # Generate spikes (force no spike during refractory)
    V_eff = torch.where(in_refrac, torch.tensor(-1e6, dtype=V.dtype, device=V.device), V_next)
    spikes = (V_eff >= theta).to(V.dtype)
    
    return V_next, spikes, theta


@torch.jit.script
def fused_adaptation_update(
    u: Tensor,
    alpha: Tensor,
    spikes: Tensor,
    u_decay: Tensor,
) -> Tensor:
    """
    JIT-compiled adaptation variable update.
    
    Args:
        u: [B, N, K] adaptation variables
        alpha: [B, N, K] adaptation strengths
        spikes: [B, N] binary spikes
        u_decay: [K] decay factors
    
    Returns:
        u_next: Updated adaptation variables
    """
    # Decay
    u_next = u * u_decay.view(1, 1, -1)
    
    # Add spike contribution
    spike_mask = spikes.unsqueeze(-1)  # [B, N, 1]
    u_next = u_next + spike_mask * alpha
    
    return u_next


@torch.jit.script
def batched_scatter_add_2d(
    target: Tensor,
    indices: Tensor,
    values: Tensor,
) -> Tensor:
    """
    Optimized batched scatter_add for spike propagation.
    
    Args:
        target: [B, N] target tensor
        indices: [E] post-synaptic indices
        values: [B, E] values to add
    
    Returns:
        target: Updated tensor (in-place)
    """
    batch_size = values.shape[0]
    
    # Expand indices for batch dimension
    indices_expanded = indices.unsqueeze(0).expand(batch_size, -1)
    
    # Scatter add
    target.scatter_add_(1, indices_expanded, values)
    
    return target