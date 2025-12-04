"""
Recurrent network implementation with ring buffer for synaptic delays.
"""

import torch
from torch import Tensor
from typing import Optional, Dict
import numpy as np

from .params import MATNeuronParams, RecurrentParams
from .neuron import MATNeuronCore


def generate_connectivity(
    params: RecurrentParams,
    device: torch.device = torch.device('cpu'),
    dtype: torch.dtype = torch.float32,
    seed: Optional[int] = None,
) -> Dict[str, Tensor]:
    """
    Generate random connectivity following the C++ implementation.
    
    Args:
        params: Recurrent network parameters
        device: Device for tensors
        dtype: Data type
        seed: Random seed for reproducibility
    
    Returns:
        Dictionary with:
            'pre_idx': [E] pre-synaptic neuron indices
            'post_idx': [E] post-synaptic neuron indices
            'w': [E] synaptic weights (absolute values)
            'delay_step': [E] delays in time steps
            'is_excit': [E] boolean, True if excitatory connection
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
    
    # Generate connections (matching C++ logic exactly)
    for i in range(N):
        # Connections from excitatory neurons (j < N_e)
        for j in range(N_e):
            if i == j:
                continue
            
            # Determine probability based on post-synaptic type
            p = params.p_EE if i < N_e else params.p_EI
            
            if torch.rand(1).item() < p:
                # Log-normal weight
                w = torch.distributions.LogNormal(
                    params.W_E_mu, params.W_E_sigma
                ).sample().item()
                
                # Excitatory delay: uniform [delay_E_min, delay_E_max]
                delay_ms = torch.rand(1).item() * (params.delay_E_max - params.delay_E_min) + params.delay_E_min
                
                pre_list.append(j)
                post_list.append(i)
                w_list.append(w)
                delay_list.append(delay_ms)
                is_excit_list.append(True)
        
        # Connections from inhibitory neurons (j >= N_e)
        for j in range(N_e, N):
            if i == j:
                continue
            
            # Determine probability
            p = params.p_IE if i < N_e else params.p_II
            
            if torch.rand(1).item() < p:
                # Normal weight (truncated to positive)
                w = -1.0
                while w <= 0:
                    w = torch.randn(1).item() * params.W_I_sigma + params.W_I_mu
                
                # Inhibitory delay: uniform [delay_I_min, delay_I_max]
                delay_ms = torch.rand(1).item() * (params.delay_I_max - params.delay_I_min) + params.delay_I_min
                
                pre_list.append(j)
                post_list.append(i)
                w_list.append(w)
                delay_list.append(delay_ms)
                is_excit_list.append(False)
    
    # Convert to tensors
    E = len(pre_list)
    
    if E == 0:
        # No connections
        return {
            'pre_idx': torch.empty(0, dtype=torch.long, device=device),
            'post_idx': torch.empty(0, dtype=torch.long, device=device),
            'w': torch.empty(0, dtype=dtype, device=device),
            'delay_step': torch.empty(0, dtype=torch.long, device=device),
            'is_excit': torch.empty(0, dtype=torch.bool, device=device),
            'E': 0,
            'N': N,
        }
    
    # Assuming dt from neuron params (use a default or pass it)
    dt = 0.1  # This should match MATNeuronParams.dt
    # dt = neuron_params.dt
    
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


class MATRecurrentCore:
    """
    Recurrent MAT network with ring buffer for delays.
    
    Supports batch simulation on GPU.
    """
    
    def __init__(
        self,
        neuron_core: MATNeuronCore,
        conn: Dict[str, Tensor],
        params: RecurrentParams,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        """
        Args:
            neuron_core: MATNeuronCore instance
            conn: Connectivity dictionary from generate_connectivity()
            params: Recurrent network parameters
            device: Device for computation
            dtype: Data type
        """
        self.neuron = neuron_core
        self.conn = conn
        self.p = params
        self.device = device or torch.device('cpu')
        self.dtype = dtype
        
        self.N_e = params.N_e
        self.N_i = params.N_i
        self.N = self.N_e + self.N_i
        
        # Ring buffer size
        self.max_delay_step = int(params.max_delay_ms / neuron_core.p.dt) + 1
        
        # Move neuron core to device
        self.neuron.to(self.device)
        
        # Setup connectivity tensors
        self._setup_conn_tensors()
        
        # Excitatory/inhibitory neuron mask
        self.is_exc = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self.is_exc[:self.N_e] = True
        
        # State
        self.buffer_E = None
        self.buffer_I = None
        self.now_step = 0
        self.batch_size = 0
    
    def _setup_conn_tensors(self):
        """Move connectivity tensors to device."""
        self.pre_idx = self.conn['pre_idx'].to(self.device)
        self.post_idx = self.conn['post_idx'].to(self.device)
        self.w = self.conn['w'].to(self.device, dtype=self.dtype)
        self.delay_step = self.conn['delay_step'].to(self.device)
        self.is_excit = self.conn['is_excit'].to(self.device)
        self.E = self.conn['E']
    
    def reset_state(
        self,
        batch_size: int = 1,
        generator: Optional[torch.Generator] = None,
    ):
        """
        Reset network state.
        
        Args:
            batch_size: Number of parallel simulations
            generator: Random generator for neuron initialization
        """
        self.batch_size = batch_size
        shape = (batch_size, self.N)
        
        # Reset neurons
        is_exc_batch = self.is_exc.unsqueeze(0).expand(batch_size, -1)
        self.neuron.reset_state(
            shape=shape,
            is_exc=is_exc_batch,
            randomize_A1_exc=True,
            generator=generator,
        )
        
        # Reset ring buffers
        # Shape: [max_delay_step, batch_size, N]
        self.buffer_E = torch.zeros(
            self.max_delay_step, batch_size, self.N,
            device=self.device, dtype=self.dtype
        )
        self.buffer_I = torch.zeros(
            self.max_delay_step, batch_size, self.N,
            device=self.device, dtype=self.dtype
        )
        
        self.now_step = 0
    
    def set_spike_in_ringbuffer(
        self,
        prob: float = 0.05,
        generator: Optional[torch.Generator] = None,
    ):
        """
        Initialize ring buffer with random spikes (matching C++ pre-spike logic).
        
        Args:
            prob: Probability of a neuron having spiked in the past
            generator: Random generator
        """
        for i in range(self.N):
            if torch.rand(1, generator=generator).item() < prob:
                # Random time in past
                past_step = int(torch.rand(1, generator=generator).item() * self.max_delay_step)
                
                # Find all outgoing connections from neuron i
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
    
    def step(
        self,
        I_ext_E: Optional[Tensor] = None,
        I_ext_I: Optional[Tensor] = None,
        generator: Optional[torch.Generator] = None,
        training: bool = False,
    ) -> Tensor:
        """
        Single time step of recurrent network simulation.
        
        Args:
            I_ext_E: External excitatory current [batch_size, N] (optional)
            I_ext_I: External inhibitory current [batch_size, N] (optional)
            generator: Random generator
            training: If True, use surrogate gradients
        
        Returns:
            spikes: [batch_size, N] spike tensor
        """
        # Get current buffer index
        idx = self.now_step % self.max_delay_step
        
        # Read from ring buffer
        I_syn_E = self.buffer_E[idx].clone()  # [batch_size, N]
        I_syn_I = self.buffer_I[idx].clone()
        
        # Add external input if provided
        if I_ext_E is not None:
            I_syn_E = I_syn_E + I_ext_E
        if I_ext_I is not None:
            I_syn_I = I_syn_I + I_ext_I
        
        # Clear current buffer slot
        self.buffer_E[idx].zero_()
        self.buffer_I[idx].zero_()
        
        # Expand is_exc to batch dimension
        is_exc_batch = self.is_exc.unsqueeze(0).expand(self.batch_size, -1)
        
        # Update neurons
        spikes = self.neuron.step(
            I_syn_E=I_syn_E,
            I_syn_I=I_syn_I,
            is_exc=is_exc_batch,
            r_E=self.p.r_E,
            r_I=self.p.r_I,
            now=self.now_step * self.neuron.p.dt,
            generator=generator,
            training=training,
        )  # [batch_size, N]
        
        # Propagate spikes to future time steps
        if self.E > 0:  # Only if there are connections
            self._propagate_spikes(spikes)
        
        self.now_step += 1
        
        return spikes
    
    def _propagate_spikes(self, spikes: Tensor):
        """
        Write spikes to ring buffer at appropriate future time steps.
        
        Args:
            spikes: [batch_size, N] spike tensor
        """
        # Extract pre-synaptic spikes
        # spikes: [B, N], pre_idx: [E]
        # pre_spikes: [B, E]
        pre_spikes = spikes[:, self.pre_idx]  # [batch_size, E]
        
        # Effective weights (scaled by spikes)
        # w: [E], pre_spikes: [B, E]
        eff = pre_spikes * self.w.unsqueeze(0)  # [B, E]
        
        # Group by delay to minimize scatter operations
        unique_delays = torch.unique(self.delay_step)
        
        for delay in unique_delays:
            delay_mask = (self.delay_step == delay)
            
            if not delay_mask.any():
                continue
            
            target_idx = (self.now_step + delay.item()) % self.max_delay_step
            
            # Get connections with this delay
            eff_delay = eff[:, delay_mask]  # [B, E_d]
            post_delay = self.post_idx[delay_mask]  # [E_d]
            is_exc_delay = self.is_excit[delay_mask]  # [E_d]
            
            # Separate excitatory and inhibitory
            exc_mask = is_exc_delay
            inh_mask = ~is_exc_delay
            
            # Excitatory connections
            if exc_mask.any():
                eff_E = eff_delay[:, exc_mask]  # [B, E_exc]
                post_E = post_delay[exc_mask]  # [E_exc]
                
                # Scatter add to buffer
                # For each batch, for each edge, add to buffer[target_idx, batch, post]
                for b in range(self.batch_size):
                    self.buffer_E[target_idx, b].index_add_(
                        0, post_E, eff_E[b]
                    )
            
            # Inhibitory connections
            if inh_mask.any():
                eff_I = eff_delay[:, inh_mask]  # [B, E_inh]
                post_I = post_delay[inh_mask]  # [E_inh]
                
                for b in range(self.batch_size):
                    self.buffer_I[target_idx, b].index_add_(
                        0, post_I, eff_I[b]
                    )
    
    def to(self, device: torch.device):
        """Move all components to device."""
        self.device = device
        self.neuron.to(device)
        self._setup_conn_tensors()
        self.is_exc = self.is_exc.to(device)
        
        if self.buffer_E is not None:
            self.buffer_E = self.buffer_E.to(device)
            self.buffer_I = self.buffer_I.to(device)
        
        return self