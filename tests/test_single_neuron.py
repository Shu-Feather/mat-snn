"""
Unit tests for single neuron dynamics.
"""

import torch
import numpy as np
import pytest

from mat_snn.core import (
    MATNeuronParams,
    MATNeuronCore,
    simulate_single_neuron,
)


def test_neuron_initialization():
    """Test neuron can be initialized without errors."""
    params = MATNeuronParams()
    neuron = MATNeuronCore(params)
    
    assert neuron.p.dt == 0.1
    assert neuron.K == 2  # Two adaptation timescales
    assert not neuron.state_initialized


def test_neuron_reset():
    """Test state reset."""
    params = MATNeuronParams()
    neuron = MATNeuronCore(params)
    
    is_exc = torch.tensor([True], dtype=torch.bool)
    neuron.reset_state(shape=(1,), is_exc=is_exc)
    
    assert neuron.state_initialized
    assert neuron.V.shape == (1,)
    assert neuron.u.shape == (1, 2)
    assert neuron.alpha.shape == (1, 2)


def test_neuron_step():
    """Test single step update."""
    params = MATNeuronParams()
    neuron = MATNeuronCore(params)
    
    is_exc = torch.tensor([True], dtype=torch.bool)
    neuron.reset_state(shape=(1,), is_exc=is_exc)
    
    I_syn_E = torch.zeros(1)
    I_syn_I = torch.zeros(1)
    
    spikes = neuron.step(I_syn_E, I_syn_I, is_exc, training=False)
    
    assert spikes.shape == (1,)
    assert spikes.dtype == neuron.dtype


def test_neuron_voltage_bounds():
    """Test voltage stays within reasonable bounds."""
    params = MATNeuronParams(I_ext_exc=2.0)
    neuron = MATNeuronCore(params)
    
    is_exc = torch.tensor([True], dtype=torch.bool)
    neuron.reset_state(shape=(1,), is_exc=is_exc)
    
    # Run for 1000 steps
    for _ in range(1000):
        I_syn_E = torch.zeros(1)
        I_syn_I = torch.zeros(1)
        neuron.step(I_syn_E, I_syn_I, is_exc, training=False)
    
    # Voltage should be within reasonable range
    assert neuron.V.item() > -100
    assert neuron.V.item() < 0  # Below threshold typically


def test_neuron_spike_generation():
    """Test that neuron can generate spikes."""
    params = MATNeuronParams(I_ext_exc=2.5)  # High input
    neuron = MATNeuronCore(params)
    
    is_exc = torch.tensor([True], dtype=torch.bool)
    neuron.reset_state(shape=(1,), is_exc=is_exc)
    
    spike_count = 0
    for _ in range(10000):  # 1 second
        I_syn_E = torch.zeros(1)
        I_syn_I = torch.zeros(1)
        spikes = neuron.step(I_syn_E, I_syn_I, is_exc, training=False)
        spike_count += spikes.item()
    
    # Should have some spikes
    assert spike_count > 0
    # Firing rate should be reasonable (not too high)
    firing_rate = spike_count / 1.0  # Hz
    assert firing_rate < 200  # Sanity check


def test_batch_simulation():
    """Test batch processing."""
    params = MATNeuronParams()
    neuron = MATNeuronCore(params)
    
    batch_size = 10
    is_exc = torch.ones(batch_size, dtype=torch.bool)
    neuron.reset_state(shape=(batch_size,), is_exc=is_exc)
    
    I_syn_E = torch.zeros(batch_size)
    I_syn_I = torch.zeros(batch_size)
    
    spikes = neuron.step(I_syn_E, I_syn_I, is_exc, training=False)
    
    assert spikes.shape == (batch_size,)


def test_gpu_compatibility():
    """Test GPU execution if available."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    
    params = MATNeuronParams()
    device = torch.device('cuda')
    neuron = MATNeuronCore(params, device=device)
    
    is_exc = torch.tensor([True], device=device, dtype=torch.bool)
    neuron.reset_state(shape=(1,), is_exc=is_exc)
    
    I_syn_E = torch.zeros(1, device=device)
    I_syn_I = torch.zeros(1, device=device)
    
    spikes = neuron.step(I_syn_E, I_syn_I, is_exc, training=False)
    
    assert spikes.device.type == 'cuda'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])