"""
MAT (Multi-timescale Adaptive Threshold) neuron core implementation.
Matches the C++ implementation exactly.
"""

import torch
from torch import Tensor
from typing import Optional
import math

from .params import MATNeuronParams
from .surrogate import spike_fn


class MATNeuronCore:
    """
    Core MAT neuron dynamics with vectorized operations.
    
    Implements:
        τ_m * dV/dt = -(V - E_L) + R_m * I_tot + σ_V√(2 * τ_m) * ξ_V(t)
        
        where I_tot = I_ext + I_syn
              I_syn = r_E * I_E - r_I * I_I
        
        τ_E * dI_E/dt = -I_E + Σ_j W_ij δ(t - t_j^spike - d_ij)
        τ_I * dI_I/dt = -I_I + Σ_j W_ij δ(t - t_j^spike - d_ij)
        
        τ_bg * dI_ext/dt = -(I_ext - μ_ext) + σ_I√(2/τ_bg) * ξ_I(t)
        
        θ(t) = ω + Σ_k u_k(t)
        τ_k * du_k/dt = -u_k
        
        Spike if V(t) ≥ θ(t), then:
            u_k(t+) = u_k(t-) + α_k
            refrac_count = t_ref / dt
    
    All tensors support arbitrary batch dimensions.
    """
    
    def __init__(
        self,
        params: MATNeuronParams,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        spike_grad_fn = spike_fn,
    ):
        """
        Args:
            params: MAT neuron parameters
            device: Device to place tensors on
            dtype: Data type for tensors
            spike_grad_fn: Surrogate gradient function for spikes
        """
        self.p = params
        self.device = device or torch.device('cpu')
        self.dtype = dtype
        self.spike_grad_fn = spike_grad_fn
        
        # Pre-compute constants (matching C++ implementation)
        self.dt_noise = math.sqrt(self.p.dt)
        
        # Convert parameters to tensors for efficient operations
        self._setup_param_tensors()
        
        # State variables (initialized in reset_state)
        self.state_initialized = False
        self.V = None
        self.I_E = None
        self.I_I = None
        self.I_bg = None
        self.u = None  # [*shape, K] where K = number of adaptation timescales
        self.refrac_count = None
        self.t_last = None  # Track last spike time for each neuron
        
        # Shape info
        self.shape = None
        self.K = len(self.p.mat_tau)  # Number of adaptation timescales
    
    def _setup_param_tensors(self):
        """Convert scalar parameters to tensors for efficient computation."""
        # MAT timescales
        self.mat_tau_tensor = torch.tensor(
            self.p.mat_tau, device=self.device, dtype=self.dtype
        )  # [K]
        
        # MAT amplitudes (will be set per neuron type in reset_state)
        self.mat_A_exc_tensor = torch.tensor(
            self.p.mat_A_exc, device=self.device, dtype=self.dtype
        )  # [K]
        
        self.mat_A_inh_tensor = torch.tensor(
            self.p.mat_A_inh, device=self.device, dtype=self.dtype
        )  # [K]

        # Pre-create scalar tensors
        self.tau_m_exc_t = torch.tensor(
            self.p.tau_m_exc, device=self.device, dtype=self.dtype
        )
        self.tau_m_inh_t = torch.tensor(
            self.p.tau_m_inh, device=self.device, dtype=self.dtype
        )
        self.omega_exc_t = torch.tensor(
            self.p.omega_exc, device=self.device, dtype=self.dtype
        )
        self.omega_inh_t = torch.tensor(
            self.p.omega_inh, device=self.device, dtype=self.dtype
        )
        self.I_ext_exc_t = torch.tensor(
            self.p.I_ext_exc, device=self.device, dtype=self.dtype
        )
        self.I_ext_inh_t = torch.tensor(
            self.p.I_ext_inh, device=self.device, dtype=self.dtype
        )
        self.sigma_I_exc_t = torch.tensor(
            self.p.sigma_I_exc, device=self.device, dtype=self.dtype
        )
        self.sigma_I_inh_t = torch.tensor(
            self.p.sigma_I_inh, device=self.device, dtype=self.dtype
        )
    
    def reset_state(
        self,
        shape: tuple,
        is_exc: Optional[Tensor] = None,
        randomize_A1_exc: bool = True,
        generator: Optional[torch.Generator] = None,
    ):
        """
        Reset all state variables.
        
        Args:
            shape: Shape of neuron population (e.g., (N,) or (B, N))
            is_exc: Boolean tensor indicating excitatory neurons [shape]
                   If None, all neurons are treated as excitatory
            randomize_A1_exc: If True, randomize A1 for excitatory neurons
                             following N(1.5, 0.25^2) as in C++ code
            generator: Random generator for reproducibility
        """
        self.shape = shape
        
        # Initialize membrane potential with small random variation
        # Matching C++: -65.0 + 5.0*Uniform(0,1) = U(-65, -60)
        self.V = torch.empty(shape, device=self.device, dtype=self.dtype)
        self.V.uniform_(-65.0, -60.0, generator=generator)
        
        # Initialize synaptic currents
        self.I_E = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self.I_I = torch.zeros(shape, device=self.device, dtype=self.dtype)
        
        # Initialize background current to mean value
        if is_exc is not None:
            I_ext_mean = torch.where(
                is_exc,
                torch.tensor(self.p.I_ext_exc, device=self.device, dtype=self.dtype),
                torch.tensor(self.p.I_ext_inh, device=self.device, dtype=self.dtype),
            )
        else:
            I_ext_mean = torch.full(
                shape, self.p.I_ext_exc, device=self.device, dtype=self.dtype
            )
        self.I_bg = I_ext_mean.clone()
        
        # Initialize adaptation variables u_k
        # Shape: [*shape, K]
        u_shape = (*shape, self.K)
        self.u = torch.zeros(u_shape, device=self.device, dtype=self.dtype)
        
        # Initialize MAT amplitudes α_k for each neuron
        # Shape: [*shape, K]
        self.alpha = torch.zeros(u_shape, device=self.device, dtype=self.dtype)
        
        if is_exc is not None:
            # Broadcast is_exc to [*shape, K]
            is_exc_expanded = is_exc.unsqueeze(-1).expand(u_shape)
            
            # Set excitatory amplitudes
            alpha_exc = self.mat_A_exc_tensor.unsqueeze(0).expand(u_shape)
            
            # Randomize A1 for excitatory neurons (matching C++: rand_normal(1.5, 0.25))
            if randomize_A1_exc:
                alpha_exc_clone = alpha_exc.clone()
                A1_random = torch.normal(
                    mean=1.5,
                    std=0.25,
                    size=(*shape, 1),
                    device=self.device,
                    dtype=self.dtype,
                    generator=generator,
                )
                # Replace first component (k=0) with random value
                alpha_exc_clone[..., 0:1] = A1_random
                alpha_exc = alpha_exc_clone
            
            # Set inhibitory amplitudes
            alpha_inh = self.mat_A_inh_tensor.unsqueeze(0).expand(u_shape)
            
            # Select based on neuron type
            self.alpha = torch.where(is_exc_expanded, alpha_exc, alpha_inh)
        else:
            # All excitatory
            self.alpha = self.mat_A_exc_tensor.unsqueeze(0).expand(u_shape).clone()
            if randomize_A1_exc:
                A1_random = torch.normal(
                    mean=1.5,
                    std=0.25,
                    size=(*shape, 1),
                    device=self.device,
                    dtype=self.dtype,
                    generator=generator,
                )
                self.alpha[..., 0:1] = A1_random
        
        # Initialize refractory counter (in time steps)
        self.refrac_count = torch.zeros(shape, device=self.device, dtype=self.dtype)
        
        # Track last spike time (for reference, not used in main dynamics)
        self.t_last = torch.full(
            shape, -self.p.t_ref - 1.0, device=self.device, dtype=self.dtype
        )
        
        self.state_initialized = True
    
    def get_threshold(self) -> Tensor:
        """
        Compute current threshold θ(t) = ω + Σ_k u_k(t).
        
        Returns:
            Threshold tensor [*shape]
        """
        # Sum over adaptation components
        theta_adapt = self.u.sum(dim=-1)  # [*shape]
        
        # Add base threshold ω (set per neuron in step() based on is_exc)
        # For now, return adaptation part only
        return theta_adapt
    
    def step(
        self,
        I_syn_E: Tensor,
        I_syn_I: Tensor,
        is_exc: Tensor,
        r_E: float = 1.0,
        r_I: float = 1.0,
        now: float = 0.0,
        generator: Optional[torch.Generator] = None,
        training: bool = False,
    ) -> Tensor:
        """
        Single time step update.
        
        Args:
            I_syn_E: Excitatory synaptic input [*shape]
            I_syn_I: Inhibitory synaptic input [*shape]
            is_exc: Boolean tensor indicating excitatory neurons [*shape]
            r_E: Global excitatory feedback strength
            r_I: Global inhibitory feedback strength
            now: Current time (ms) - for tracking only
            generator: Random generator
            training: If True, use surrogate gradient; if False, hard threshold
        
        Returns:
            spikes: Binary spike tensor [*shape]
        """
        assert self.state_initialized, "Must call reset_state() first"
        
        # Get neuron type-specific parameters
        # tau_m = torch.where(
        #     is_exc,
        #     torch.tensor(self.p.tau_m_exc, device=self.device, dtype=self.dtype),
        #     torch.tensor(self.p.tau_m_inh, device=self.device, dtype=self.dtype),
        # )  # [*shape]
        
        # omega = torch.where(
        #     is_exc,
        #     torch.tensor(self.p.omega_exc, device=self.device, dtype=self.dtype),
        #     torch.tensor(self.p.omega_inh, device=self.device, dtype=self.dtype),
        # )  # [*shape]
        
        # I_ext_mean = torch.where(
        #     is_exc,
        #     torch.tensor(self.p.I_ext_exc, device=self.device, dtype=self.dtype),
        #     torch.tensor(self.p.I_ext_inh, device=self.device, dtype=self.dtype),
        # )
        
        # sigma_I = torch.where(
        #     is_exc,
        #     torch.tensor(self.p.sigma_I_exc, device=self.device, dtype=self.dtype),
        #     torch.tensor(self.p.sigma_I_inh, device=self.device, dtype=self.dtype),
        # )

        # use pre-created tensors for efficiency
        tau_m = torch.where(is_exc, self.tau_m_exc_t, self.tau_m_inh_t)
        omega = torch.where(is_exc, self.omega_exc_t, self.omega_inh_t)
        I_ext_mean = torch.where(is_exc, self.I_ext_exc_t, self.I_ext_inh_t)
        sigma_I = torch.where(is_exc, self.sigma_I_exc_t, self.sigma_I_inh_t)
        
        # ================== 1. Update Background Current (OU Process) ==================
        # τ_bg * dI_bg/dt = -(I_bg - μ) + σ_I√(2 * τ_bg) * ξ(t)
        dt = self.p.dt

        # Drift term increment
        dI_bg = -(self.I_bg - I_ext_mean) / self.p.tau_bg * dt  # [*shape]

        if self.p.sigma_I_exc > 0 or self.p.sigma_I_inh > 0:
            noise_I = torch.randn(
                self.shape, device=self.device, dtype=self.dtype, generator=generator
            )
            # OU noise increment: σ_I * sqrt(2 * dt / τ_bg) * N(0,1)
            dI_bg = dI_bg + sigma_I * math.sqrt(2.0 * dt / self.p.tau_bg) * noise_I

        # Apply increment
        self.I_bg = self.I_bg + dI_bg
        
        # ================== 2. Update Synaptic Currents ==================
        # τ_E * dI_E/dt = -I_E + input_E
        # τ_I * dI_I/dt = -I_I + input_I
        self.I_E = self.I_E + (-self.I_E / self.p.tau_E + I_syn_E) * self.p.dt
        self.I_I = self.I_I + (-self.I_I / self.p.tau_I + I_syn_I) * self.p.dt
        
        # ================== 3. Update Adaptation Variables u_k ==================
        # τ_k * du_k/dt = -u_k
        # Shape: [*shape, K]
        tau_expanded = self.mat_tau_tensor.view(*([1] * len(self.shape)), self.K)
        self.u = self.u - (self.u / tau_expanded) * self.p.dt
        
        # ================== 4. Compute Total Current ==================
        # Check refractory period (in time steps)
        in_refrac = self.refrac_count > 0
        
        # Total synaptic current (apply recurrent strength)
        I_syn_total = r_E * self.I_E - r_I * self.I_I
        
        # Outside refractory period, include synaptic input
        I_tot = torch.where(
            in_refrac,
            self.I_bg,  # Only background during refractory
            self.I_bg + I_syn_total
        )
        
        # ================== 5. Update Membrane Potential ==================
        # dV/dt = [-(V - E_L) + R_m * I_tot] / τ_m + σ_V√(2/τ_m) * ξ_V(t)
        dt = self.p.dt

        # Drift increment
        dV = (-(self.V - self.p.E_L) + self.p.R_m * I_tot) / tau_m * dt  # [*shape]

        # Add voltage noise (OU-like)
        if self.p.sigma_V > 0:
            noise_V = torch.randn(
                self.shape, device=self.device, dtype=self.dtype, generator=generator
            )
            # σ_V * sqrt(2 * dt / τ_m) * N(0,1)
            noise_scale_V = torch.sqrt(2.0 * dt / tau_m)
            dV = dV + self.p.sigma_V * noise_scale_V * noise_V

        self.V = self.V + dV
        
        # Check for voltage overflow (matching C++ error checking)
        if torch.any((self.V > 100) | (self.V < -200)):
            if training:
                # During training: clamp and warn
                import warnings
                warnings.warn(
                    f"Voltage out of range at t={now:.2f} ms: "
                    f"[{self.V.min():.2f}, {self.V.max():.2f}] mV. Clamping."
                )
                self.V = torch.clamp(self.V, -200, 100)
            else:
                bad_idx = torch.where((self.V > 100) | (self.V < -200))
                print(f"ERROR: Voltage out of range at t={now} ms")
                print(f"V range: [{self.V.min():.2f}, {self.V.max():.2f}] mV")
                print(f"Bad indices: {bad_idx}")
                raise ValueError("Membrane potential out of acceptable range")
        
        # ================== 6. Compute Threshold ==================
        theta_adapt = self.u.sum(dim=-1)  # [*shape]
        theta = omega + theta_adapt
        
        # ================== 7. Generate Spikes ==================
        # Prevent spikes during refractory period
        V_eff = torch.where(in_refrac, -1e6, self.V)  # Force V << theta during refrac
        
        if training:
            # Use surrogate gradient
            spikes = self.spike_grad_fn(V_eff - theta)
        else:
            # Hard threshold
            spikes = (V_eff >= theta).to(self.dtype)
        
        # ================== 8. Post-Spike Updates ==================
        # Increase adaptation variables
        spike_mask = spikes > 0.5  # Boolean mask
        
        if spike_mask.any():
            # Expand spike_mask to [*shape, K]
            spike_mask_expanded = spike_mask.unsqueeze(-1).expand_as(self.u)
            
            # Increase u_k by α_k for spiking neurons
            self.u = torch.where(spike_mask_expanded, self.u + self.alpha, self.u)
            
            # Reset refractory counter
            refrac_steps = self.p.t_ref / self.p.dt
            self.refrac_count = torch.where(
                spike_mask,
                torch.full_like(self.refrac_count, refrac_steps),
                self.refrac_count
            )
            
            # Optional: reset voltage (C++ code doesn't reset, just uses refractory)
            if self.p.v_reset is not None:
                self.V = torch.where(spike_mask, self.p.v_reset, self.V)
            
            # Track last spike time
            self.t_last = torch.where(spike_mask, now, self.t_last)
        
        # Decrement refractory counter
        self.refrac_count = torch.clamp(self.refrac_count - 1, min=0)
        
        return spikes
    
    def to(self, device: torch.device):
        """Move all state tensors to device."""
        self.device = device
        self._setup_param_tensors()
        
        if self.state_initialized:
            self.V = self.V.to(device)
            self.I_E = self.I_E.to(device)
            self.I_I = self.I_I.to(device)
            self.I_bg = self.I_bg.to(device)
            self.u = self.u.to(device)
            self.alpha = self.alpha.to(device)
            self.refrac_count = self.refrac_count.to(device)
            self.t_last = self.t_last.to(device)
        
        return self