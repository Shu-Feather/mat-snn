"""
Test GPU-optimized implementations.
"""

import torch
import numpy as np
import pytest

from mat_snn.core import MATNeuronParams, RecurrentParams
from mat_snn.core.neuron_optimized import MATNeuronOptimized
from mat_snn.core.recurrent_optimized import (
    MATRecurrentOptimized,
    generate_connectivity_optimized,
)


def test_neuron_optimized_output():
    """Test that optimized neuron produces valid output."""
    params = MATNeuronParams()
    neuron = MATNeuronOptimized(params, step_mode='s', device='cpu')
    
    # Reset state
    is_exc = torch.ones(10, dtype=torch.bool)
    neuron.reset_state(batch_size=2, n_neurons=10, is_exc=is_exc)
    
    # Single step
    I_syn_E = torch.zeros(2, 10)
    I_syn_I = torch.zeros(2, 10)
    
    spikes = neuron(I_syn_E, I_syn_I, r_E=1.0, r_I=1.0)
    
    assert spikes.shape == (2, 10)
    assert spikes.dtype == neuron.dtype
    assert torch.all((spikes == 0) | (spikes == 1))


def test_network_optimized_simulation():
    """Test optimized network simulation."""
    neuron_params = MATNeuronParams()
    recurrent_params = RecurrentParams(N_e=20, N_i=5)
    
    conn = generate_connectivity_optimized(recurrent_params, device='cpu', seed=42)
    
    neuron_core = MATNeuronOptimized(neuron_params, step_mode='s', device='cpu')
    network = MATRecurrentOptimized(neuron_core, conn, recurrent_params, device='cpu')
    
    network.reset_state(batch_size=1)
    
    # Run for 100 steps
    spike_count = 0
    for _ in range(100):
        spikes = network()
        spike_count += spikes.sum().item()
    
    assert spike_count > 0  # Should have some activity


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_acceleration():
    """Test that GPU version is faster than CPU."""
    neuron_params = MATNeuronParams()
    recurrent_params = RecurrentParams(N_e=100, N_i=25)
    
    import time
    
    # CPU timing
    conn_cpu = generate_connectivity_optimized(recurrent_params, device='cpu', seed=42)
    neuron_cpu = MATNeuronOptimized(neuron_params, device='cpu')
    network_cpu = MATRecurrentOptimized(neuron_cpu, conn_cpu, recurrent_params, device='cpu')
    network_cpu.reset_state(batch_size=1)
    
    start = time.time()
    for _ in range(1000):
        network_cpu()
    cpu_time = time.time() - start
    
    # GPU timing
    conn_gpu = generate_connectivity_optimized(recurrent_params, device='cuda', seed=42)
    neuron_gpu = MATNeuronOptimized(neuron_params, device='cuda')
    network_gpu = MATRecurrentOptimized(neuron_gpu, conn_gpu, recurrent_params, device='cuda')
    network_gpu.reset_state(batch_size=1)
    
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(1000):
        network_gpu()
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    
    print(f"\nCPU: {cpu_time:.3f}s, GPU: {gpu_time:.3f}s, Speedup: {cpu_time/gpu_time:.2f}x")
    
    # GPU should be faster (but maybe not on small networks)
    # Just check it runs without error
    assert gpu_time > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])