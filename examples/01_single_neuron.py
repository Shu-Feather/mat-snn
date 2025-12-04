"""
Example 1: Single MAT neuron simulation
Demonstrates basic neuron dynamics and plotting.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt

from mat_snn.core import (
    MATNeuronParams,
    MATNeuronCore,
    simulate_single_neuron,
    constant_current,
)


def main():
    # Set random seed
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Create neuron parameters (matching C++ defaults)
    params = MATNeuronParams(
        tau_m_exc=20.0,
        E_L=-70.0,
        R_m=10.0,
        omega_exc=-55.0,
        mat_A_exc=[1.5, 0.5],
        mat_tau=[10.0, 200.0],
        dt=0.1,
    )
    
    # Create neuron core
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    neuron = MATNeuronCore(params, device=device)
    
    # Simulation parameters
    T_ms = 1000.0  # 1 second
    T_steps = int(T_ms / params.dt)
    
    # Create constant input current
    I_amplitude = torch.tensor([1.5], device=device)  # nA
    I_seq = constant_current(I_amplitude, T_steps, noise_std=0.1)
    
    # Run simulation
    print(f"\nSimulating single excitatory neuron for {T_ms} ms...")
    results = simulate_single_neuron(
        neuron,
        T_steps=T_steps,
        I_ext_seq=I_seq,
        is_excitatory=True,
        record_all=True,
    )
    
    # Extract results
    spikes = results['spikes'].numpy()
    V = results['V'].numpy()
    theta = results['theta'].numpy()
    I_bg = results['I_bg'].numpy()
    u = results['u'].numpy()  # [T, K]
    
    time = np.arange(T_steps) * params.dt
    
    # Compute firing rate
    spike_times = time[spikes > 0.5]
    firing_rate = len(spike_times) / (T_ms / 1000.0)
    print(f"Firing rate: {firing_rate:.2f} Hz")
    print(f"Total spikes: {len(spike_times)}")
    
    # Plotting
    fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True)
    
    # Membrane potential and threshold
    axes[0].plot(time, V, 'b-', linewidth=0.5, label='V(t)')
    axes[0].plot(time, theta, 'r--', linewidth=0.8, label='θ(t)')
    axes[0].axhline(params.E_L, color='gray', linestyle=':', alpha=0.5, label='E_L')
    axes[0].set_ylabel('Voltage (mV)')
    axes[0].legend(loc='upper right')
    axes[0].set_title('Single MAT Neuron Dynamics')
    axes[0].grid(alpha=0.3)
    
    # Spikes
    spike_idx = np.where(spikes > 0.5)[0]
    axes[1].plot(time[spike_idx], np.ones_like(spike_idx), 'k|', markersize=10)
    axes[1].set_ylabel('Spikes')
    axes[1].set_ylim([0.5, 1.5])
    axes[1].set_yticks([])
    axes[1].grid(alpha=0.3)
    
    # Adaptation variables
    axes[2].plot(time, u[:, 0], label='u₁ (fast, τ=10ms)', linewidth=0.8)
    axes[2].plot(time, u[:, 1], label='u₂ (slow, τ=200ms)', linewidth=0.8)
    axes[2].set_ylabel('Adaptation (mV)')
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    
    # Background current
    axes[3].plot(time, I_bg, 'g-', linewidth=0.5)
    axes[3].axhline(params.I_ext_exc, color='gray', linestyle='--', alpha=0.5)
    axes[3].set_ylabel('I_bg (nA)')
    axes[3].grid(alpha=0.3)
    
    # Input current
    axes[4].plot(time, I_seq[:, 0].cpu().numpy(), 'purple', linewidth=0.5)
    axes[4].set_ylabel('I_input (nA)')
    axes[4].set_xlabel('Time (ms)')
    axes[4].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('single_neuron_dynamics.png', dpi=150)
    print("\nPlot saved to 'single_neuron_dynamics.png'")
    plt.show()


if __name__ == '__main__':
    main()