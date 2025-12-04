"""
GPU-optimized recurrent network with batched spike propagation.
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Dict
import numpy as np

from .params import RecurrentParams
from .neuron_optimized import MATNeuronOptimized


class MATRecurrentOptimized(nn.Module):
    """
    GPU-optimized recurrent MAT network.
    
    Key optimizations:
    1. Batch-parallel spike propagation
    2. Sparse connectivity using scatter operations
    3. Fused ring buffer updates
    4. Memory-efficient state management
    """
    
    def __init__(
        self,
        neuron_core: MATNeuronOptimized,
        conn: Dict[str, Tensor],
        params: RecurrentParams,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        """
        Args:
            neuron_core: Optimized MAT neuron core
            conn: Connectivity dictionary
            params: Recurrent parameters
            device: Device
            dtype: Data type
        """
        super().__init__()
        
        self.neuron = neuron_core
        self.p = params
        self.device = device or torch.device('cpu')
        self.dtype = dtype
        
        self.N_e = params.N_e
        self.N_i = params.N_i
        self.N = self.N_e + self.N_i
        
        # Ring buffer size
        self.max_delay_step = int(params.max_delay_ms / neuron_core.dt) + 1
        
        # Setup connectivity
        self._setup_connectivity(conn)
        
        # Excitatory/inhibitory mask
        self.register_buffer('is_exc', torch.zeros(self.N, dtype=torch.bool))
        self.is_exc[:self.N_e] = True
        
        # State
        self.buffer_E = None
        self.buffer_I = None
        self.now_step = 0
        self.batch_size = 0
    
    def _setup_connectivity(self, conn: Dict[str, Tensor]):
        """Setup connectivity tensors on device."""
        self.E = conn['E']  # Number of edges
        
        if self.E == 0:
            # No connections
            self.register_buffer('pre_idx', torch.empty(0, dtype=torch.long))
            self.register_buffer('post_idx', torch.empty(0, dtype=torch.long))
            self.register_buffer('w', torch.empty(0, dtype=self.dtype))
            self.register_buffer('delay_step', torch.empty(0, dtype=torch.long))
            self.register_buffer('is_excit', torch.empty(0, dtype=torch.bool))
            return
        
        # Move to device and register as buffers
        self.register_buffer('pre_idx', conn['pre_idx'].to(self.device))
        self.register_buffer('post_idx', conn['post_idx'].to(self.device))
        self.register_buffer('w', conn['w'].to(self.device, dtype=self.dtype))
        self.register_buffer('delay_step', conn['delay_step'].to(self.device))
        self.register_buffer('is_excit', conn['is_excit'].to(self.device))
        
        # Pre-compute unique delays for efficient scatter
        self.unique_delays = torch.unique(self.delay_step)
    
    def reset_state(
        self,
        batch_size: int,
        generator: Optional[torch.Generator] = None,
    ):
        """Reset network state."""
        self.batch_size = batch_size
        
        # Reset neurons
        is_exc_batch = self.is_exc.unsqueeze(0).expand(batch_size, -1)
        self.neuron.reset_state(
            batch_size=batch_size,
            n_neurons=self.N,
            is_exc=self.is_exc,
            randomize_A1_exc=True,
            generator=generator,
        )
        
        # Reset ring buffers: [max_delay_step, batch_size, N]
        self.buffer_E = torch.zeros(
            self.max_delay_step, batch_size, self.N,
            device=self.device, dtype=self.dtype
        )
        self.buffer_I = torch.zeros(
            self.max_delay_step, batch_size, self.N,
            device=self.device, dtype=self.dtype
        )
        
        self.now_step = 0
    
    def set_spike_in_ringbuffer(self, prob: float = 0.05):
        """Initialize ring buffer with random pre-spikes."""
        for i in range(self.N):
            if torch.rand(1).item() < prob:
                past_step = int(torch.rand(1).item() * self.max_delay_step)
                
                # Find outgoing connections
                outgoing_mask = (self.pre_idx == i)
                
                if not outgoing_mask.any():
                    continue
                
                post_neurons = self.post_idx[outgoing_mask]
                weights = self.w[outgoing_mask]
                delays = self.delay_step[outgoing_mask]
                is_exc_conn = self.is_excit[outgoing_mask]
                
                # Write to buffers
                for b in range(self.batch_size):
                    for j, w, d, exc in zip(post_neurons, weights, delays, is_exc_conn):
                        target_step = (past_step + d.item()) % self.max_delay_step
                        
                        if exc:
                            self.buffer_E[target_step, b, j] += w.item()
                        else:
                            self.buffer_I[target_step, b, j] += w.item()
    
    def _propagate_spikes_optimized(self, spikes: Tensor):
        """
        GPU-optimized spike propagation using batched scatter operations.
        
        Args:
            spikes: [batch_size, N] spike tensor
        """
        if self.E == 0:
            return
        
        # Extract pre-synaptic spikes: [batch_size, E]
        pre_spikes = spikes[:, self.pre_idx]
        
        # Effective weights (scaled by spikes): [batch_size, E]
        eff = pre_spikes * self.w.unsqueeze(0)
        
        # Group by unique delays for efficient scatter
        for delay in self.unique_delays:
            delay_mask = (self.delay_step == delay)
            
            if not delay_mask.any():
                continue
            
            target_idx = (self.now_step + delay.item()) % self.max_delay_step
            
            # Get connections with this delay
            eff_delay = eff[:, delay_mask]  # [batch_size, E_d]
            post_delay = self.post_idx[delay_mask]  # [E_d]
            is_exc_delay = self.is_excit[delay_mask]  # [E_d]
            
            # Separate excitatory and inhibitory
            exc_mask = is_exc_delay
            inh_mask = ~is_exc_delay
            
            # Excitatory connections - batched scatter_add
            if exc_mask.any():
                eff_E = eff_delay[:, exc_mask]  # [batch_size, E_exc]
                post_E = post_delay[exc_mask]  # [E_exc]
                
                # Use scatter_add for GPU-efficient accumulation
                # Expand post indices for batch dimension
                post_E_expanded = post_E.unsqueeze(0).expand(self.batch_size, -1)
                
                self.buffer_E[target_idx].scatter_add_(
                    1,  # Dimension 1 (neuron dimension)
                    post_E_expanded,
                    eff_E
                )
            
            # Inhibitory connections - batched scatter_add
            if inh_mask.any():
                eff_I = eff_delay[:, inh_mask]  # [batch_size, E_inh]
                post_I = post_delay[inh_mask]  # [E_inh]
                
                post_I_expanded = post_I.unsqueeze(0).expand(self.batch_size, -1)
                
                self.buffer_I[target_idx].scatter_add_(
                    1,
                    post_I_expanded,
                    eff_I
                )
    
    def forward(
        self,
        I_ext_E: Optional[Tensor] = None,
        I_ext_I: Optional[Tensor] = None,
        generator: Optional[torch.Generator] = None,
        training: bool = False,
    ) -> Tensor:
        """
        Single time step of network simulation.
        
        Args:
            I_ext_E: [batch_size, N] external excitatory input (optional)
            I_ext_I: [batch_size, N] external inhibitory input (optional)
            generator: Random generator
            training: Use surrogate gradients if True
        
        Returns:
            spikes: [batch_size, N]
        """
        # Get current buffer index
        idx = self.now_step % self.max_delay_step
        
        # Read from ring buffer
        I_syn_E = self.buffer_E[idx].clone()  # [batch_size, N]
        I_syn_I = self.buffer_I[idx].clone()
        
        # Add external input
        if I_ext_E is not None:
            I_syn_E = I_syn_E + I_ext_E
        if I_ext_I is not None:
            I_syn_I = I_syn_I + I_ext_I
        
        # Clear current buffer slot (in-place for memory efficiency)
        self.buffer_E[idx].zero_()
        self.buffer_I[idx].zero_()
        
        # Update neurons
        spikes = self.neuron(
            I_syn_E=I_syn_E,
            I_syn_I=I_syn_I,
            r_E=self.p.r_E,
            r_I=self.p.r_I,
            generator=generator,
            training=training,
        )  # [batch_size, N]
        
        # Propagate spikes to future time steps
        self._propagate_spikes_optimized(spikes)
        
        self.now_step += 1
        
        return spikes


def generate_connectivity_optimized(
    params: RecurrentParams,
    device: torch.device = torch.device('cpu'),
    dtype: torch.dtype = torch.float32,
    seed: Optional[int] = None,
) -> Dict[str, Tensor]:
    """
    Generate connectivity (same as before, but ensure tensors are on device).
    
    Returns:
        Dictionary with connectivity information
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    N_e = params.N_e
    N_i = params.N_i
    N = N_e + N_i
    
    pre_list = []
    post_list = []
    w_list = []
    delay_list = []
    is_excit_list = []
    
    # Generate connections
    for i in range(N):
        # From excitatory neurons
        for j in range(N_e):
            if i == j:
                continue
            
            p = params.p_EE if i < N_e else params.p_EI
            
            if torch.rand(1).item() < p:
                w = torch.distributions.LogNormal(
                    params.W_E_mu, params.W_E_sigma
                ).sample().item()
                
                delay_ms = torch.rand(1).item() * (params.delay_E_max - params.delay_E_min) + params.delay_E_min
                
                pre_list.append(j)
                post_list.append(i)
                w_list.append(w)
                delay_list.append(delay_ms)
                is_excit_list.append(True)
        
        # From inhibitory neurons
        for j in range(N_e, N):
            if i == j:
                continue
            
            p = params.p_IE if i < N_e else params.p_II
            
            if torch.rand(1).item() < p:
                w = -1.0
                while w <= 0:
                    w = torch.randn(1).item() * params.W_I_sigma + params.W_I_mu
                
                delay_ms = torch.rand(1).item() * (params.delay_I_max - params.delay_I_min) + params.delay_I_min
                
                pre_list.append(j)
                post_list.append(i)
                w_list.append(w)
                delay_list.append(delay_ms)
                is_excit_list.append(False)
    
    E = len(pre_list)
    
    if E == 0:
        return {
            'pre_idx': torch.empty(0, dtype=torch.long, device=device),
            'post_idx': torch.empty(0, dtype=torch.long, device=device),
            'w': torch.empty(0, dtype=dtype, device=device),
            'delay_step': torch.empty(0, dtype=torch.long, device=device),
            'is_excit': torch.empty(0, dtype=torch.bool, device=device),
            'E': 0,
            'N': N,
        }
    
    dt = 0.1  # Should match neuron params
    
    conn = {
        'pre_idx': torch.tensor(pre_list, dtype=torch.long, device=device),
        'post_idx': torch.tensor(post_list, dtype=torch.long, device=device),
        'w': torch.tensor(w_list, dtype=dtype, device=device),
        'delay_step': torch.tensor(
            [int(d / dt) for d in delay_list], dtype=torch.long, device=device
        ),
        'is_excit': torch.tensor(is_excit_list, dtype=torch.bool, device=device),
        'E': E,
        'N': N,
    }

    return conn