"""
Example 2: Random recurrent network simulation
Demonstrates network dynamics, spike rasters, and statistics.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from time import time

from mat_snn.core import (
    MATNeuronParams,
    RecurrentParams,
    MATNeuronCore,
    MATRecurrentCore,

    generate_connectivity,
    simulate_recurrent,
    spikes_to_times,
    compute_lv,
    compute_population_rate,
)


def plot_raster(spike_times_list, N_e, N_i, max_time, save_path='raster.png'):
    """
    Plot spike raster for excitatory and inhibitory neurons.
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    
    # Excitatory neurons
    for i in range(min(N_e, 200)):  # Plot max 200 neurons
        times = spike_times_list[i]
        if len(times) > 0:
            axes[0].plot(times, np.ones_like(times) * i, 'b.', markersize=1)
    
    axes[0].set_ylabel('Excitatory Neuron #')
    axes[0].set_xlim([0, max_time])
    axes[0].set_ylim([0, min(N_e, 200)])
    axes[0].set_title('Spike Raster Plot')
    axes[0].grid(alpha=0.3)
    
    # Inhibitory neurons
    for i in range(N_e, min(N_e + N_i, N_e + 50)):  # Plot max 50 inh neurons
        times = spike_times_list[i]
        if len(times) > 0:
            axes[1].plot(times, np.ones_like(times) * (i - N_e), 'r.', markersize=1)
    
    axes[1].set_ylabel('Inhibitory Neuron #')
    axes[1].set_xlabel('Time (ms)')
    axes[1].set_xlim([0, max_time])
    axes[1].set_ylim([0, min(N_i, 50)])
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Raster plot saved to '{save_path}'")
    plt.show()


def plot_statistics(firing_rates, lv_values, N_e, save_path='statistics.png'):
    """
    Plot firing rate and Lv distributions.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Firing rate histogram
    axes[0, 0].hist(firing_rates[:N_e], bins=30, alpha=0.7, color='blue', 
                    label='Excitatory', edgecolor='black')
    axes[0, 0].set_xlabel('Firing Rate (Hz)')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title('Excitatory Neuron Firing Rates')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    axes[0, 1].hist(firing_rates[N_e:], bins=20, alpha=0.7, color='red',
                    label='Inhibitory', edgecolor='black')
    axes[0, 1].set_xlabel('Firing Rate (Hz)')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title('Inhibitory Neuron Firing Rates')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # Lv histogram
    lv_exc = lv_values[:N_e]
    lv_inh = lv_values[N_e:]
    
    # Remove NaN values
    lv_exc = lv_exc[~np.isnan(lv_exc)]
    lv_inh = lv_inh[~np.isnan(lv_inh)]
    
    axes[1, 0].hist(lv_exc, bins=30, alpha=0.7, color='blue',
                    label='Excitatory', edgecolor='black')
    axes[1, 0].set_xlabel('Lv')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].set_title('Excitatory Neuron Lv')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    axes[1, 1].hist(lv_inh, bins=20, alpha=0.7, color='red',
                    label='Inhibitory', edgecolor='black')
    axes[1, 1].set_xlabel('Lv')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title('Inhibitory Neuron Lv')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Statistics plot saved to '{save_path}'")
    plt.show()


def main():
    # Set random seed
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Parameters (matching C++ defaults)
    neuron_params = MATNeuronParams(
        tau_m_exc=20.0,
        tau_m_inh=10.0,
        E_L=-70.0,
        R_m=10.0,
        sigma_V=0.5,
        tau_E=1.0,
        tau_I=2.0,
        tau_bg=2.0,
        I_ext_exc=1.2,
        I_ext_inh=1.0,
        sigma_I_exc=0.3,
        sigma_I_inh=0.25,
        mat_tau=[10.0, 200.0],
        mat_A_exc=[1.5, 0.5],
        mat_A_inh=[3.0, 0.0],
        omega_exc=-55.0,
        omega_inh=-57.0,
        dt=0.1,
    )
    
    recurrent_params = RecurrentParams(
        N_e=200,
        N_i=50,
        p_EE=0.125,
        p_EI=0.125,
        p_IE=0.25,
        p_II=0.25,
        W_E_mu=-1.0,
        W_E_sigma=0.5,
        W_I_mu=0.5,
        W_I_sigma=0.1,
        delay_E_min=3.0,
        delay_E_max=5.0,
        delay_I_min=2.0,
        delay_I_max=4.0,
        r_E=1.0,
        r_I=1.0,
        max_delay_ms=10.0,
    )
    
    N = recurrent_params.N
    print(f"\nNetwork size: {recurrent_params.N_e} E + {recurrent_params.N_i} I = {N} neurons")
    
    # Generate connectivity
    print("\nGenerating connectivity...")
    conn = generate_connectivity(recurrent_params, device=device, seed=seed)
    print(f"Total connections: {conn['E']}")
    print(f"  Excitatory: {conn['is_excit'].sum().item()}")
    print(f"  Inhibitory: {(~conn['is_excit']).sum().item()}")
    
    # Create network
    print("\nCreating network...")
    neuron_core = MATNeuronCore(neuron_params, device=device)
    network = MATRecurrentCore(
        neuron_core=neuron_core,
        conn=conn,
        params=recurrent_params,
        device=device,
    )
    
    # Reset state
    batch_size = 1
    network.reset_state(batch_size=batch_size)
    
    # Initialize with pre-spikes
    print("Initializing ring buffer with pre-spikes...")
    network.set_spike_in_ringbuffer(prob=0.05)
    
    # Simulation parameters
    total_time = 5000.0  # ms
    discard_time = 1000.0  # ms
    T_total = int(total_time / neuron_params.dt)
    T_discard = int(discard_time / neuron_params.dt)
    
    print(f"\nSimulating {total_time} ms (discarding first {discard_time} ms)...")
    print(f"Total steps: {T_total}")
    
    # Run simulation
    t_start = time()
    results = simulate_recurrent(
        core=network,
        T_steps=T_total,
        record_spikes=True,
        record_V=False,
        record_I=False,
        discard_steps=T_discard,
        training=False,
        verbose=True,
    )
    t_end = time()
    
    print(f"\nSimulation completed in {t_end - t_start:.2f} seconds")
    print(f"Speed: {T_total / (t_end - t_start):.0f} steps/second")
    
    # Extract results
    spikes = results['spikes'][:, 0, :]  # [T, N] (remove batch dimension)
    firing_rates = results['firing_rates'][0, :].numpy()  # [N]
    
    print(f"\nFiring rate statistics:")
    print(f"  Excitatory: {firing_rates[:recurrent_params.N_e].mean():.2f} ± "
          f"{firing_rates[:recurrent_params.N_e].std():.2f} Hz")
    print(f"  Inhibitory: {firing_rates[recurrent_params.N_e:].mean():.2f} ± "
          f"{firing_rates[recurrent_params.N_e:].std():.2f} Hz")
    
    # Compute Lv
    print("\nComputing local variation (Lv)...")
    spike_times_list = spikes_to_times(spikes, dt=neuron_params.dt)
    lv_values = compute_lv(spike_times_list, discard_time=0.0)  # Already discarded in recording
    
    lv_exc = lv_values[:recurrent_params.N_e]
    lv_inh = lv_values[recurrent_params.N_e:]
    lv_exc_valid = lv_exc[~np.isnan(lv_exc)]
    lv_inh_valid = lv_inh[~np.isnan(lv_inh)]
    
    if len(lv_exc_valid) > 0:
        print(f"  Excitatory Lv: {lv_exc_valid.mean():.3f} ± {lv_exc_valid.std():.3f}")
    if len(lv_inh_valid) > 0:
        print(f"  Inhibitory Lv: {lv_inh_valid.mean():.3f} ± {lv_inh_valid.std():.3f}")
    
    # Compute population rate
    print("\nComputing population firing rate...")
    time_bins, pop_rate = compute_population_rate(spikes, dt=neuron_params.dt, bin_size_ms=10.0)
    print(f"  Mean population rate: {pop_rate.mean():.2f} Hz")
    
    # Plotting
    print("\nGenerating plots...")
    
    # Spike raster
    plot_raster(
        spike_times_list,
        recurrent_params.N_e,
        recurrent_params.N_i,
        max_time=total_time - discard_time,
        save_path='recurrent_raster.png'
    )
    
    # Statistics
    plot_statistics(
        firing_rates,
        lv_values,
        recurrent_params.N_e,
        save_path='recurrent_statistics.png'
    )
    
    # Population rate
    plt.figure(figsize=(12, 4))
    plt.plot(time_bins, pop_rate, 'k-', linewidth=0.8)
    plt.xlabel('Time (ms)')
    plt.ylabel('Population Rate (Hz)')
    plt.title('Population Firing Rate')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('population_rate.png', dpi=150)
    print("Population rate plot saved to 'population_rate.png'")
    plt.show()
    
    print("\nSimulation complete!")


if __name__ == '__main__':
    main()