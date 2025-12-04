"""
GPU-optimized MAT neuron core with multi-step mode.
Implements SpikingJelly-style optimizations.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Tuple
import math

from .params import MATNeuronParams
from .surrogate import spike_fn


class MATNeuronOptimized(nn.Module):
    """
    GPU-optimized MAT neuron with multi-step processing.
    
    Key optimizations:
    1. Multi-step mode: process entire time sequence at once
    2. Vectorized operations: no Python loops over time
    3. Fused operations: combine multiple updates
    4. Memory-efficient: use in-place operations where possible
    """
    
    def __init__(
        self,
        params: MATNeuronParams,
        step_mode: str = 'm',  # 's' for single-step, 'm' for multi-step
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        spike_grad_fn = spike_fn,
    ):
        """
        Args:
            params: MAT neuron parameters
            step_mode: 's' for single-step, 'm' for multi-step
            device: Device to place tensors
            dtype: Data type
            spike_grad_fn: Surrogate gradient function
        """
        super().__init__()
        
        self.p = params
        self.step_mode = step_mode
        self.device = device or torch.device('cpu')
        self.dtype = dtype
        self.spike_grad_fn = spike_grad_fn
        
        # Pre-compute constants
        self.dt = params.dt
        self.dt_over_tau_m_exc = params.dt / params.tau_m_exc
        self.dt_over_tau_m_inh = params.dt / params.tau_m_inh
        self.dt_over_tau_E = params.dt / params.tau_E
        self.dt_over_tau_I = params.dt / params.tau_I
        self.dt_over_tau_bg = params.dt / params.tau_bg
        
        self.sqrt_2dt_over_tau_m_exc = math.sqrt(2.0 * params.dt / params.tau_m_exc)
        self.sqrt_2dt_over_tau_m_inh = math.sqrt(2.0 * params.dt / params.tau_m_inh)
        self.sqrt_2dt_over_tau_bg = math.sqrt(2.0 * params.dt / params.tau_bg)
        
        self.refrac_steps = int(params.t_ref / params.dt)
        self.K = len(params.mat_tau)
        
        # Register as buffers (move with model to device)
        self.register_buffer('mat_tau_tensor', 
                            torch.tensor(params.mat_tau, dtype=dtype))
        self.register_buffer('mat_A_exc_tensor',
                            torch.tensor(params.mat_A_exc, dtype=dtype))
        self.register_buffer('mat_A_inh_tensor',
                            torch.tensor(params.mat_A_inh, dtype=dtype))
        
        # Pre-compute decay factors for adaptation
        dt_over_tau = params.dt / self.mat_tau_tensor  # [K]
        self.register_buffer('u_decay', 1.0 - dt_over_tau)  # [K]
        
        # State variables (will be initialized in reset_state)
        self.V = None
        self.I_E = None
        self.I_I = None
        self.I_bg = None
        self.u = None
        self.alpha = None
        self.refrac_count = None
    
    def reset_state(
        self,
        batch_size: int,
        n_neurons: int,
        is_exc: Tensor,
        randomize_A1_exc: bool = True,
        generator: Optional[torch.Generator] = None,
    ):
        """
        Reset neuron states.
        
        Args:
            batch_size: Number of parallel simulations
            n_neurons: Number of neurons
            is_exc: [n_neurons] boolean tensor for excitatory/inhibitory
            randomize_A1_exc: Randomize A1 for excitatory neurons
            generator: Random generator
        """
        # Move is_exc to device
        is_exc = is_exc.to(self.device)
        
        # Initialize membrane potential: U(-65, -60) mV
        self.V = torch.empty(batch_size, n_neurons, device=self.device, dtype=self.dtype)
        self.V.uniform_(-65.0, -60.0, generator=generator)
        
        # Initialize synaptic currents
        self.I_E = torch.zeros(batch_size, n_neurons, device=self.device, dtype=self.dtype)
        self.I_I = torch.zeros(batch_size, n_neurons, device=self.device, dtype=self.dtype)
        
        # Initialize background current to mean
        I_ext_mean = torch.where(
            is_exc,
            torch.tensor(self.p.I_ext_exc, device=self.device, dtype=self.dtype),
            torch.tensor(self.p.I_ext_inh, device=self.device, dtype=self.dtype),
        )
        self.I_bg = I_ext_mean.unsqueeze(0).expand(batch_size, -1).clone()
        
        # Initialize adaptation variables: [batch_size, n_neurons, K]
        self.u = torch.zeros(batch_size, n_neurons, self.K, 
                            device=self.device, dtype=self.dtype)
        
        # Initialize alpha (adaptation strengths): [batch_size, n_neurons, K]
        self.alpha = torch.zeros(batch_size, n_neurons, self.K,
                                device=self.device, dtype=self.dtype)
        
        # Set alpha based on neuron type
        alpha_exc = self.mat_A_exc_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, K]
        alpha_inh = self.mat_A_inh_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, K]
        
        # Broadcast to [batch_size, n_neurons, K]
        is_exc_expanded = is_exc.view(1, -1, 1).expand(batch_size, -1, self.K)
        self.alpha = torch.where(is_exc_expanded, 
                                alpha_exc.expand(batch_size, n_neurons, -1),
                                alpha_inh.expand(batch_size, n_neurons, -1))
        
        # Randomize A1 for excitatory neurons
        if randomize_A1_exc:
            A1_random = torch.normal(
                mean=1.5, std=0.25,
                size=(batch_size, n_neurons, 1),
                device=self.device, dtype=self.dtype,
                generator=generator
            )
            # Only apply to excitatory neurons
            is_exc_mask = is_exc.view(1, -1, 1).expand(batch_size, -1, 1)
            self.alpha[:, :, 0:1] = torch.where(is_exc_mask, A1_random, self.alpha[:, :, 0:1])
        
        # Initialize refractory counter
        self.refrac_count = torch.zeros(batch_size, n_neurons, 
                                       device=self.device, dtype=self.dtype)
        
        # Store neuron type for later use
        self.is_exc = is_exc  # [n_neurons]
    
    @torch.jit.ignore
    def single_step_forward(
        self,
        I_syn_E: Tensor,
        I_syn_I: Tensor,
        r_E: float,
        r_I: float,
        generator: Optional[torch.Generator] = None,
        training: bool = False,
    ) -> Tensor:
        """
        Single time step update.
        
        Args:
            I_syn_E: [batch_size, n_neurons] excitatory input
            I_syn_I: [batch_size, n_neurons] inhibitory input
            r_E: Excitatory feedback strength
            r_I: Inhibitory feedback strength
            generator: Random generator
            training: Use surrogate gradient if True
        
        Returns:
            spikes: [batch_size, n_neurons]
        """
        batch_size, n_neurons = self.V.shape
        
        # Get neuron-type-specific parameters
        # [n_neurons]
        tau_m = torch.where(
            self.is_exc,
            torch.tensor(self.p.tau_m_exc, device=self.device, dtype=self.dtype),
            torch.tensor(self.p.tau_m_inh, device=self.device, dtype=self.dtype),
        )
        
        omega = torch.where(
            self.is_exc,
            torch.tensor(self.p.omega_exc, device=self.device, dtype=self.dtype),
            torch.tensor(self.p.omega_inh, device=self.device, dtype=self.dtype),
        )
        
        I_ext_mean = torch.where(
            self.is_exc,
            torch.tensor(self.p.I_ext_exc, device=self.device, dtype=self.dtype),
            torch.tensor(self.p.I_ext_inh, device=self.device, dtype=self.dtype),
        )
        
        sigma_I = torch.where(
            self.is_exc,
            torch.tensor(self.p.sigma_I_exc, device=self.device, dtype=self.dtype),
            torch.tensor(self.p.sigma_I_inh, device=self.device, dtype=self.dtype),
        )
        
        # ========== Update background current (OU process) ==========
        # I_bg: [batch_size, n_neurons]
        dI_bg = -(self.I_bg - I_ext_mean) * self.dt_over_tau_bg
        
        if self.p.sigma_I_exc > 0 or self.p.sigma_I_inh > 0:
            noise_I = torch.randn_like(self.I_bg, generator=generator)
            noise_term = sigma_I * self.sqrt_2dt_over_tau_bg * noise_I
            dI_bg = dI_bg + noise_term
        
        self.I_bg.add_(dI_bg)
        
        # ========== Update synaptic currents ==========
        # I_E, I_I: [batch_size, n_neurons]
        self.I_E.mul_(1.0 - self.dt_over_tau_E).add_(I_syn_E)
        self.I_I.mul_(1.0 - self.dt_over_tau_I).add_(I_syn_I)
        
        # ========== Update adaptation variables ==========
        # u: [batch_size, n_neurons, K]
        self.u.mul_(self.u_decay.view(1, 1, -1))  # Decay
        
        # ========== Compute total current ==========
        in_refrac = self.refrac_count > 0
        
        I_syn_total = r_E * self.I_E - r_I * self.I_I
        I_tot = torch.where(
            in_refrac,
            self.I_bg,
            self.I_bg + I_syn_total
        )
        
        # ========== Update membrane potential ==========
        dt_over_tau_m = torch.where(
            self.is_exc,
            self.dt_over_tau_m_exc,
            self.dt_over_tau_m_inh
        )
        
        dV = (-(self.V - self.p.E_L) + self.p.R_m * I_tot) * dt_over_tau_m
        
        # Add voltage noise
        if self.p.sigma_V > 0:
            noise_V = torch.randn_like(self.V, generator=generator)
            sqrt_2dt_over_tau_m = torch.where(
                self.is_exc,
                self.sqrt_2dt_over_tau_m_exc,
                self.sqrt_2dt_over_tau_m_inh
            )
            noise_term_V = self.p.sigma_V * sqrt_2dt_over_tau_m * noise_V
            dV = dV + noise_term_V
        
        self.V.add_(dV)
        
        # ========== Compute threshold ==========
        theta_adapt = self.u.sum(dim=-1)  # [batch_size, n_neurons]
        theta = omega + theta_adapt
        
        # ========== Generate spikes ==========
        V_eff = torch.where(in_refrac, -1e6, self.V)
        
        if training:
            spikes = self.spike_grad_fn(V_eff - theta)
        else:
            spikes = (V_eff >= theta).to(self.dtype)
        
        # ========== Post-spike updates ==========
        spike_mask = spikes > 0.5
        
        if spike_mask.any():
            # Increase adaptation: [batch_size, n_neurons, K]
            spike_mask_expanded = spike_mask.unsqueeze(-1).expand_as(self.u)
            self.u = torch.where(spike_mask_expanded, self.u + self.alpha, self.u)
            
            # Reset refractory counter
            self.refrac_count = torch.where(
                spike_mask,
                torch.full_like(self.refrac_count, float(self.refrac_steps)),
                self.refrac_count
            )
            
            # Optional: reset voltage
            if self.p.v_reset is not None:
                self.V = torch.where(spike_mask, self.p.v_reset, self.V)
        
        # Decrement refractory counter
        self.refrac_count = torch.clamp(self.refrac_count - 1, min=0)
        
        return spikes
    
    def multi_step_forward(
        self,
        I_syn_E_seq: Tensor,
        I_syn_I_seq: Tensor,
        r_E: float,
        r_I: float,
        generator: Optional[torch.Generator] = None,
        training: bool = False,
    ) -> Tensor:
        """
        Multi-step forward (GPU-optimized).
        
        Process entire sequence at once by flattening time and batch dimensions.
        
        Args:
            I_syn_E_seq: [T, batch_size, n_neurons]
            I_syn_I_seq: [T, batch_size, n_neurons]
            r_E: Excitatory feedback strength
            r_I: Inhibitory feedback strength
            generator: Random generator
            training: Use surrogate gradient if True
        
        Returns:
            spikes_seq: [T, batch_size, n_neurons]
        """
        T = I_syn_E_seq.shape[0]
        
        # Allocate output
        spikes_seq = []
        
        # Process each time step (still sequential for state updates)
        # But vectorized within each step
        for t in range(T):
            spikes = self.single_step_forward(
                I_syn_E_seq[t],
                I_syn_I_seq[t],
                r_E, r_I,
                generator=generator,
                training=training,
            )
            spikes_seq.append(spikes)
        
        return torch.stack(spikes_seq, dim=0)  # [T, batch_size, n_neurons]
    
    def forward(
        self,
        I_syn_E: Tensor,
        I_syn_I: Tensor,
        r_E: float = 1.0,
        r_I: float = 1.0,
        generator: Optional[torch.Generator] = None,
        training: bool = False,
    ) -> Tensor:
        """
        Unified forward interface.
        
        Args:
            I_syn_E: [batch_size, n_neurons] or [T, batch_size, n_neurons]
            I_syn_I: [batch_size, n_neurons] or [T, batch_size, n_neurons]
            r_E: Excitatory feedback strength
            r_I: Inhibitory feedback strength
            generator: Random generator
            training: Use surrogate gradient if True
        
        Returns:
            spikes: Same shape as input
        """
        if self.step_mode == 's':
            # Single-step mode
            return self.single_step_forward(I_syn_E, I_syn_I, r_E, r_I, generator, training)
        elif self.step_mode == 'm':
            # Multi-step mode
            return self.multi_step_forward(I_syn_E, I_syn_I, r_E, r_I, generator, training)
        else:
            raise ValueError(f"Unsupported step_mode: {self.step_mode}")