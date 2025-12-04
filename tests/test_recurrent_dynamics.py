"""
Unit tests for recurrent network dynamics.
"""

import torch
import numpy as np
import pytest

from mat_snn.core import (
    MATNeuronParams,
    RecurrentParams,
    MATNeuronCore,
    MATRecurrentCore,
    generate_connectivity,
    simulate_recurrent,
)


def test_connectivity_generation():
    """Test connectivity generation."""
    params = RecurrentParams(N_e=50, N_i=10)
    
    conn = generate_connectivity(params, seed=42)
    
    assert 'pre_idx' in conn
    assert 'post_idx' in conn
    assert 'w' in conn
    assert 'delay_step' in conn
    assert 'is_excit' in conn
    assert conn['E'] > 0  # Should have some connections
    
    # Check weights are positive
    assert (conn['w'] > 0).all()


def test_recurrent_network_initialization():
    """Test recurrent network can be initialized."""
    neuron_params = MATNeuronParams()
    recurrent_params = RecurrentParams(N_e=20, N_i=5)
    
    neuron_core = MATNeuronCore(neuron_params)
    conn = generate_connectivity(recurrent_params, seed=42)
    
    network = MATRecurrentCore(
        neuron_core=neuron_core,
        conn=conn,
        params=recurrent_params,
    )
    
    assert network.N == 25
    assert network.N_e == 20
    assert network.N_i == 5


def test_recurrent_network_reset():
    """Test network state reset."""
    neuron_params = MATNeuronParams()
    recurrent_params = RecurrentParams(N_e=20, N_i=5)
    
    neuron_core = MATNeuronCore(neuron_params)
    conn = generate_connectivity(recurrent_params, seed=42)
    network = MATRecurrentCore(
        neuron_core=neuron_core,
        conn=conn,
        params=recurrent_params,
    )
    
    network.reset_state(batch_size=2)
    
    assert network.batch_size == 2
    assert network.buffer_E.shape == (network.max_delay_step, 2, 25)
    assert network.buffer_I.shape == (network.max_delay_step, 2, 25)


def test_recurrent_network_step():
    """Test single network step."""
    neuron_params = MATNeuronParams()
    recurrent_params = RecurrentParams(N_e=10, N_i=5)
    
    neuron_core = MATNeuronCore(neuron_params)
    conn = generate_connectivity(recurrent_params, seed=42)
    network = MATRecurrentCore(
        neuron_core=neuron_core,
        conn=conn,
        params=recurrent_params,
    )
    
    network.reset_state(batch_size=1)
    
    spikes = network.step()
    
    assert spikes.shape == (1, 15)
    assert spikes.dtype == neuron_params.dt.__class__.__name__ != 'float'  # Should be tensor


def test_recurrent_network_activity():
    """Test network generates activity over time."""
    neuron_params = MATNeuronParams(I_ext_exc=1.5, I_ext_inh=1.2)
    recurrent_params = RecurrentParams(N_e=50, N_i=10, r_E=0.8, r_I=0.8)
    
    neuron_core = MATNeuronCore(neuron_params)
    conn = generate_connectivity(recurrent_params, seed=42)
    network = MATRecurrentCore(
        neuron_core=neuron_core,
        conn=conn,
        params=recurrent_params,
    )
    
    network.reset_state(batch_size=1)
    network.set_spike_in_ringbuffer(prob=0.1)
    
    # Run for 1000 steps (100 ms)
    total_spikes = 0
    for _ in range(1000):
        spikes = network.step()
        total_spikes += spikes.sum().item()
    
    # Should have some activity
    assert total_spikes > 0
    
    # Average firing rate should be reasonable
    N = recurrent_params.N
    T_s = 1000 * neuron_params.dt / 1000.0  # in seconds
    avg_rate = total_spikes / (N * T_s)
    assert 0.1 < avg_rate < 100  # Between 0.1 and 100 Hz


def test_simulate_recurrent():
    """Test high-level simulation function."""
    neuron_params = MATNeuronParams()
    recurrent_params = RecurrentParams(N_e=30, N_i=10)
    
    neuron_core = MATNeuronCore(neuron_params)
    conn = generate_connectivity(recurrent_params, seed=42)
    network = MATRecurrentCore(
        neuron_core=neuron_core,
        conn=conn,
        params=recurrent_params,
    )
    
    network.reset_state(batch_size=1)
    
    results = simulate_recurrent(
        core=network,
        T_steps=1000,
        record_spikes=True,
        record_V=True,
        discard_steps=0,
        verbose=False,
    )
    
    assert 'spikes' in results
    assert 'V' in results
    assert 'firing_rates' in results
    
    assert results['spikes'].shape == (1000, 1, 40)
    assert results['V'].shape == (1000, 1, 40)


def test_batch_recurrent_simulation():
    """Test batch simulation."""
    neuron_params = MATNeuronParams()
    recurrent_params = RecurrentParams(N_e=20, N_i=5)
    
    neuron_core = MATNeuronCore(neuron_params)
    conn = generate_connectivity(recurrent_params, seed=42)
    network = MATRecurrentCore(
        neuron_core=neuron_core,
        conn=conn,
        params=recurrent_params,
    )
    
    batch_size = 4
    network.reset_state(batch_size=batch_size)
    
    results = simulate_recurrent(
        core=network,
        T_steps=500,
        record_spikes=True,
        discard_steps=0,
        verbose=False,
    )
    
    assert results['spikes'].shape == (500, batch_size, 25)


def test_external_input():
    """Test network with external input."""
    neuron_params = MATNeuronParams()
    recurrent_params = RecurrentParams(N_e=20, N_i=5)
    
    neuron_core = MATNeuronCore(neuron_params)
    conn = generate_connectivity(recurrent_params, seed=42)
    network = MATRecurrentCore(
        neuron_core=neuron_core,
        conn=conn,
        params=recurrent_params,
    )
    
    network.reset_state(batch_size=1)
    
    T_steps = 500
    # Strong input to first 10 neurons
    I_ext_E = torch.zeros(T_steps, 1, 25)
    I_ext_E[:, :, :10] = 2.0
    
    results = simulate_recurrent(
        core=network,
        T_steps=T_steps,
        I_ext_E_seq=I_ext_E,
        record_spikes=True,
        discard_steps=0,
        verbose=False,
    )
    
    # First 10 neurons should have higher firing rate
    rates = results['firing_rates'][0, :].numpy()
    assert rates[:10].mean() > rates[10:20].mean()


def test_gpu_recurrent():
    """Test recurrent network on GPU."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    
    device = torch.device('cuda')
    neuron_params = MATNeuronParams()
    recurrent_params = RecurrentParams(N_e=100, N_i=25)
    
    neuron_core = MATNeuronCore(neuron_params, device=device)
    conn = generate_connectivity(recurrent_params, device=device, seed=42)
    network = MATRecurrentCore(
        neuron_core=neuron_core,
        conn=conn,
        params=recurrent_params,
        device=device,
    )
    
    network.reset_state(batch_size=2)
    
    # Run a few steps
    for _ in range(100):
        spikes = network.step()
        assert spikes.device.type == 'cuda'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])