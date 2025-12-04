"""
Visualize results from a single simulation directory.

Usage:
    python scripts/visualize_simulation.py benchmark_quick/rs_0.70_miss_0.00_rep_0
    python scripts/visualize_simulation.py benchmark_quick/rs_1.00_miss_0.30_rep_1 --save-dir figures
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import argparse
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from mat_snn.viz import plot_spike_raster, plot_rate_distribution, plot_lv_distribution
from mat_snn.core.metrics import spikes_to_times
import torch


def load_simulation_data(sim_dir: str) -> dict:
    """
    Load all data from a simulation directory.
    
    Args:
        sim_dir: Path to simulation directory
    
    Returns:
        Dictionary with all loaded data
    """
    sim_dir = Path(sim_dir)
    
    if not sim_dir.exists():
        raise FileNotFoundError(f"Directory not found: {sim_dir}")
    
    print(f"Loading data from: {sim_dir}")
    
    data = {}
    
    # Load metadata
    meta_path = sim_dir / 'meta.json'
    if meta_path.exists():
        with open(meta_path, 'r') as f:
            data['meta'] = json.load(f)
        print(f"  ✓ Loaded metadata")
    else:
        print(f"  ⚠ meta.json not found")
        data['meta'] = {}
    
    # Load numpy arrays
    arrays_to_load = {
        'spikes': 'spikes.npy',
        'W': 'W.npy',
        'firing_rates': 'firing_rates.npy',
        'lv': 'lv.npy',
        'mask': 'mask.npy',
    }
    
    for key, filename in arrays_to_load.items():
        file_path = sim_dir / filename
        if file_path.exists():
            data[key] = np.load(file_path)
            print(f"  ✓ Loaded {filename}: shape {data[key].shape}")
        else:
            print(f"  ⚠ {filename} not found")
            data[key] = None
    
    # Load sparse connectivity if available
    sparse_path = sim_dir / 'W_sparse.npz'
    if sparse_path.exists():
        sparse_data = np.load(sparse_path)
        data['W_sparse'] = {
            'pre_idx': sparse_data['pre_idx'],
            'post_idx': sparse_data['post_idx'],
            'w': sparse_data['w'],
            'is_excit': sparse_data['is_excit'],
            'delay_step': sparse_data['delay_step'],
        }
        print(f"  ✓ Loaded W_sparse.npz: {len(sparse_data['pre_idx'])} connections")
    else:
        data['W_sparse'] = None
    
    return data


def plot_connectivity_matrix(W: np.ndarray, N_e: int, ax=None, title='Connectivity Matrix'):
    """
    Plot connectivity matrix with E/I structure.
    
    Args:
        W: [N, N] connectivity matrix
        N_e: Number of excitatory neurons
        ax: Matplotlib axes
        title: Plot title
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 9))
    
    N = W.shape[0]
    N_i = N - N_e
    
    # Plot matrix
    im = ax.imshow(W, cmap='RdBu_r', aspect='auto', 
                   vmin=-np.abs(W).max(), vmax=np.abs(W).max())
    
    # Add lines separating E/I
    ax.axhline(N_e - 0.5, color='black', linewidth=2, linestyle='--', alpha=0.5)
    ax.axvline(N_e - 0.5, color='black', linewidth=2, linestyle='--', alpha=0.5)
    
    # Labels
    ax.set_xlabel('Pre-synaptic Neuron', fontsize=11)
    ax.set_ylabel('Post-synaptic Neuron', fontsize=11)
    ax.set_title(title, fontsize=12)
    
    # Add region labels
    ax.text(N_e/2, -N*0.05, 'Excitatory', ha='center', fontsize=10, fontweight='bold')
    ax.text(N_e + N_i/2, -N*0.05, 'Inhibitory', ha='center', fontsize=10, fontweight='bold')
    ax.text(-N*0.05, N_e/2, 'E', va='center', fontsize=10, fontweight='bold', rotation=90)
    ax.text(-N*0.05, N_e + N_i/2, 'I', va='center', fontsize=10, fontweight='bold', rotation=90)
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Connection Strength', fontsize=10)
    
    # Statistics
    n_connections = np.sum(W != 0)
    sparsity = 1 - n_connections / (N * N - N)  # Exclude diagonal
    
    stats_text = f'Connections: {n_connections}\nSparsity: {sparsity:.2%}'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    return ax


def plot_weight_distribution(W: np.ndarray, N_e: int, ax=None):
    """
    Plot distribution of connection weights.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    N = W.shape[0]
    
    # Separate E and I weights
    mask_exc = W > 0
    mask_inh = W < 0
    
    weights_exc = W[mask_exc]
    weights_inh = -W[mask_inh]  # Take absolute value
    
    # Plot histograms
    bins_exc = np.linspace(0, weights_exc.max(), 50)
    bins_inh = np.linspace(0, weights_inh.max(), 50)
    
    ax.hist(weights_exc, bins=bins_exc, alpha=0.6, color='blue', 
            label=f'Excitatory (n={len(weights_exc)})', edgecolor='black', linewidth=0.5)
    ax.hist(weights_inh, bins=bins_inh, alpha=0.6, color='red',
            label=f'Inhibitory (n={len(weights_inh)})', edgecolor='black', linewidth=0.5)
    
    # Statistics
    ax.axvline(weights_exc.mean(), color='darkblue', linestyle='--', linewidth=2,
               label=f'E mean: {weights_exc.mean():.3f}')
    ax.axvline(weights_inh.mean(), color='darkred', linestyle='--', linewidth=2,
               label=f'I mean: {weights_inh.mean():.3f}')
    
    ax.set_xlabel('|Weight|', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title('Weight Distribution', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    
    return ax


def plot_degree_distribution(W: np.ndarray, N_e: int, ax=None):
    """
    Plot in-degree and out-degree distributions.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Calculate degrees
    W_binary = (W != 0).astype(int)
    np.fill_diagonal(W_binary, 0)  # Exclude self-connections
    
    in_degree = W_binary.sum(axis=1)  # Incoming connections
    out_degree = W_binary.sum(axis=0)  # Outgoing connections
    
    # Separate E/I
    in_degree_e = in_degree[:N_e]
    in_degree_i = in_degree[N_e:]
    out_degree_e = out_degree[:N_e]
    out_degree_i = out_degree[N_e:]
    
    # Plot
    x = np.arange(len(in_degree))
    width = 0.35
    
    ax.bar(x[:N_e] - width/2, in_degree_e, width, alpha=0.7, color='blue', label='In-degree (E)')
    ax.bar(x[:N_e] + width/2, out_degree_e, width, alpha=0.7, color='lightblue', label='Out-degree (E)')
    
    ax.bar(x[N_e:] - width/2, in_degree_i, width, alpha=0.7, color='red', label='In-degree (I)')
    ax.bar(x[N_e:] + width/2, out_degree_i, width, alpha=0.7, color='lightcoral', label='Out-degree (I)')
    
    # Separator
    ax.axvline(N_e - 0.5, color='black', linestyle='--', linewidth=2, alpha=0.5)
    
    ax.set_xlabel('Neuron Index', fontsize=11)
    ax.set_ylabel('Degree', fontsize=11)
    ax.set_title('Connection Degrees', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis='y')
    
    # Add mean lines
    ax.axhline(in_degree_e.mean(), color='blue', linestyle=':', linewidth=1, alpha=0.5)
    ax.axhline(in_degree_i.mean(), color='red', linestyle=':', linewidth=1, alpha=0.5)
    
    return ax


def plot_spike_statistics(spikes: np.ndarray, firing_rates: np.ndarray, 
                          lv: np.ndarray, N_e: int, dt: float, ax=None):
    """
    Plot spike train statistics over time.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    
    T, N = spikes.shape
    time = np.arange(T) * dt
    
    # Compute population rate over time
    window_size = int(10 / dt)  # 10 ms window
    pop_rate_e = np.zeros(T)
    pop_rate_i = np.zeros(T)
    
    for t in range(T):
        t_start = max(0, t - window_size // 2)
        t_end = min(T, t + window_size // 2)
        
        pop_rate_e[t] = spikes[t_start:t_end, :N_e].sum() / ((t_end - t_start) * dt / 1000.0) / N_e
        pop_rate_i[t] = spikes[t_start:t_end, N_e:].sum() / ((t_end - t_start) * dt / 1000.0) / (N - N_e)
    
    # Plot
    ax.plot(time, pop_rate_e, 'b-', linewidth=1, label='Excitatory', alpha=0.7)
    ax.plot(time, pop_rate_i, 'r-', linewidth=1, label='Inhibitory', alpha=0.7)
    
    # Mean lines
    ax.axhline(firing_rates[:N_e].mean(), color='blue', linestyle='--', linewidth=2,
               label=f'E mean: {firing_rates[:N_e].mean():.2f} Hz')
    ax.axhline(firing_rates[N_e:].mean(), color='red', linestyle='--', linewidth=2,
               label=f'I mean: {firing_rates[N_e:].mean():.2f} Hz')
    
    ax.set_xlabel('Time (ms)', fontsize=11)
    ax.set_ylabel('Population Rate (Hz)', fontsize=11)
    ax.set_title('Population Firing Rate Over Time', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    
    return ax


def create_comprehensive_visualization(data: dict, save_path: str = None):
    """
    Create comprehensive multi-panel visualization.
    """
    meta = data['meta']
    N_e = meta.get('N_e', 200)
    N_i = meta.get('N_i', 50)
    N = N_e + N_i
    dt = meta.get('dt', 0.1)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
    
    # ========== Row 1: Spike Raster & Connectivity Matrix ==========
    
    # Spike raster (2 columns wide)
    ax_raster = fig.add_subplot(gs[0, :2])
    if data['spikes'] is not None:
        spike_times = spikes_to_times(torch.from_numpy(data['spikes']), dt=dt)
        
        T, N_total = data['spikes'].shape
        total_time = T * dt
        
        if total_time > 5000:  # > 5 seconds
            t_start = total_time / 2 
            t_end = total_time
            t_range = (t_start, t_end)
            raster_title = f'Spike Raster (last {(t_end - t_start)/1000:.1f}s)'
        else:
            t_range = None
            raster_title = 'Spike Raster'
        
        plot_spike_raster(
            spike_times,
            N_e=N_e,
            t_range=t_range,  
            max_neurons=min(N, 1000),
            ax=ax_raster,
            title=raster_title,
            markersize=1.0,  
        )
    
    # Connectivity matrix
    ax_W = fig.add_subplot(gs[0, 2])
    if data['W'] is not None:
        plot_connectivity_matrix(data['W'], N_e, ax=ax_W, title='Connectivity Matrix')
    
    # ========== Row 2: Firing Rates & Lv Distributions ==========
    
    # Firing rate histogram (E)
    ax_rate_e = fig.add_subplot(gs[1, 0])
    if data['firing_rates'] is not None:
        rates_e = data['firing_rates'][:N_e]
        ax_rate_e.hist(rates_e, bins=30, alpha=0.7, color='blue', edgecolor='black')
        ax_rate_e.axvline(rates_e.mean(), color='darkblue', linestyle='--', linewidth=2)
        ax_rate_e.set_xlabel('Firing Rate (Hz)', fontsize=10)
        ax_rate_e.set_ylabel('Count', fontsize=10)
        ax_rate_e.set_title(f'Excitatory Firing Rates (μ={rates_e.mean():.2f} Hz)', fontsize=11)
        ax_rate_e.grid(alpha=0.3)
    
    # Firing rate histogram (I)
    ax_rate_i = fig.add_subplot(gs[1, 1])
    if data['firing_rates'] is not None:
        rates_i = data['firing_rates'][N_e:]
        ax_rate_i.hist(rates_i, bins=20, alpha=0.7, color='red', edgecolor='black')
        ax_rate_i.axvline(rates_i.mean(), color='darkred', linestyle='--', linewidth=2)
        ax_rate_i.set_xlabel('Firing Rate (Hz)', fontsize=10)
        ax_rate_i.set_ylabel('Count', fontsize=10)
        ax_rate_i.set_title(f'Inhibitory Firing Rates (μ={rates_i.mean():.2f} Hz)', fontsize=11)
        ax_rate_i.grid(alpha=0.3)
    
    # Lv distribution
    ax_lv = fig.add_subplot(gs[1, 2])
    if data['lv'] is not None:
        lv_e = data['lv'][:N_e]
        lv_i = data['lv'][N_e:]
        lv_e_valid = lv_e[~np.isnan(lv_e)]
        lv_i_valid = lv_i[~np.isnan(lv_i)]
        
        ax_lv.hist(lv_e_valid, bins=30, alpha=0.6, color='blue', 
                   label=f'E (μ={lv_e_valid.mean():.3f})', edgecolor='black')
        ax_lv.hist(lv_i_valid, bins=20, alpha=0.6, color='red',
                   label=f'I (μ={lv_i_valid.mean():.3f})', edgecolor='black')
        ax_lv.set_xlabel('Lv', fontsize=10)
        ax_lv.set_ylabel('Count', fontsize=10)
        ax_lv.set_title('Local Variation (Irregularity)', fontsize=11)
        ax_lv.legend(fontsize=9)
        ax_lv.grid(alpha=0.3)
    
    # ========== Row 3: Weight & Degree Distributions ==========
    
    # Weight distribution
    ax_weight = fig.add_subplot(gs[2, 0])
    if data['W'] is not None:
        plot_weight_distribution(data['W'], N_e, ax=ax_weight)
    
    # Degree distribution
    ax_degree = fig.add_subplot(gs[2, 1])
    if data['W'] is not None:
        plot_degree_distribution(data['W'], N_e, ax=ax_degree)
    
    # Connection probability matrix
    ax_conn_prob = fig.add_subplot(gs[2, 2])
    if data['W'] is not None:
        # Compute actual connection probabilities
        W_binary = (data['W'] != 0).astype(float)
        np.fill_diagonal(W_binary, 0)
        
        # Average over blocks
        p_EE = W_binary[:N_e, :N_e].mean()
        p_EI = W_binary[N_e:, :N_e].mean()
        p_IE = W_binary[:N_e, N_e:].mean()
        p_II = W_binary[N_e:, N_e:].mean()
        
        prob_matrix = np.array([[p_EE, p_IE], [p_EI, p_II]])
        
        im = ax_conn_prob.imshow(prob_matrix, cmap='YlOrRd', vmin=0, vmax=0.5)
        
        # Add text annotations
        for i in range(2):
            for j in range(2):
                text = ax_conn_prob.text(j, i, f'{prob_matrix[i, j]:.3f}',
                                        ha="center", va="center", color="black", fontsize=12)
        
        ax_conn_prob.set_xticks([0, 1])
        ax_conn_prob.set_yticks([0, 1])
        ax_conn_prob.set_xticklabels(['E→', 'I→'], fontsize=10)
        ax_conn_prob.set_yticklabels(['→E', '→I'], fontsize=10)
        ax_conn_prob.set_title('Connection Probabilities', fontsize=11)
        plt.colorbar(im, ax=ax_conn_prob)
    
    # ========== Row 4: Population Activity & Metadata ==========
    
    # Population rate over time
    ax_pop = fig.add_subplot(gs[3, :2])
    if data['spikes'] is not None and data['firing_rates'] is not None:
        plot_spike_statistics(data['spikes'], data['firing_rates'], 
                             data['lv'], N_e, dt, ax=ax_pop)
    
    # Metadata and statistics
    ax_meta = fig.add_subplot(gs[3, 2])
    ax_meta.axis('off')
    
    metadata_text = f"""
SIMULATION METADATA
{'='*40}

Parameters:
  Recurrent Scale: {meta.get('recurrent_scale', 'N/A'):.2f}
  r_E: {meta.get('r_E', 'N/A'):.2f}
  r_I: {meta.get('r_I', 'N/A'):.2f}
  Missing Fraction: {meta.get('missing_frac', 'N/A'):.2f}
  Repeat: {meta.get('rep', 'N/A')}

Network:
  N_e: {N_e}
  N_i: {N_i}
  Total: {N}
  Observed: {meta.get('N_observed', 'N/A')}

Connectivity:
  Total connections: {meta.get('n_connections', 'N/A')}
  
Statistics:
  Mean Rate (E): {meta.get('mean_rate_exc', 'N/A'):.2f} Hz
  Mean Rate (I): {meta.get('mean_rate_inh', 'N/A'):.2f} Hz
  Mean Lv (E): {meta.get('mean_lv_exc', 'N/A'):.3f}
  Mean Lv (I): {meta.get('mean_lv_inh', 'N/A'):.3f}

Seed: {meta.get('seed', 'N/A')}
"""
    
    ax_meta.text(0.05, 0.95, metadata_text, transform=ax_meta.transAxes,
                fontsize=9, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # Overall title
    dir_name = meta.get('dir_name', 'Unknown')
    fig.suptitle(f'Simulation Visualization: {dir_name}', fontsize=16, y=0.995)
    
    # Save or show
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nSaved visualization to: {save_path}")
    
    return fig


def plot_observed_vs_full(data: dict, save_path: str = None):
    """
    Compare observed (subsampled) vs full network.
    """
    if data['mask'] is None or data['W'] is None:
        print("Missing mask or W data, skipping observed vs full comparison")
        return None
    
    mask = data['mask']
    W = data['W']
    N_e = data['meta'].get('N_e', 200)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Full connectivity
    ax = axes[0]
    im = ax.imshow(W, cmap='RdBu_r', aspect='auto',
                   vmin=-np.abs(W).max(), vmax=np.abs(W).max())
    ax.axhline(N_e - 0.5, color='black', linewidth=2, linestyle='--', alpha=0.5)
    ax.axvline(N_e - 0.5, color='black', linewidth=2, linestyle='--', alpha=0.5)
    ax.set_title('Full Network', fontsize=12)
    ax.set_xlabel('Pre-synaptic')
    ax.set_ylabel('Post-synaptic')
    plt.colorbar(im, ax=ax)
    
    # Observed connectivity
    ax = axes[1]
    W_obs = W[np.ix_(mask, mask)]
    N_e_obs = mask[:N_e].sum()
    
    im = ax.imshow(W_obs, cmap='RdBu_r', aspect='auto',
                   vmin=-np.abs(W).max(), vmax=np.abs(W).max())
    if N_e_obs > 0:
        ax.axhline(N_e_obs - 0.5, color='black', linewidth=2, linestyle='--', alpha=0.5)
        ax.axvline(N_e_obs - 0.5, color='black', linewidth=2, linestyle='--', alpha=0.5)
    ax.set_title(f'Observed Network ({mask.sum()}/{len(mask)} neurons)', fontsize=12)
    ax.set_xlabel('Pre-synaptic (observed)')
    ax.set_ylabel('Post-synaptic (observed)')
    plt.colorbar(im, ax=ax)
    
    # Mask visualization
    ax = axes[2]
    mask_2d = mask.astype(float).reshape(-1, 1)
    ax.imshow(mask_2d, cmap='Greys', aspect='auto')
    ax.axhline(N_e - 0.5, color='red', linewidth=2, linestyle='--')
    ax.set_title('Observation Mask', fontsize=12)
    ax.set_ylabel('Neuron Index')
    ax.set_xticks([])
    ax.set_yticks([0, N_e, len(mask)])
    ax.set_yticklabels(['0', f'{N_e} (E/I boundary)', f'{len(mask)}'])
    
    # Add statistics
    stats_text = f"""
    Total neurons: {len(mask)}
    Observed: {mask.sum()}
    Missing: {(~mask).sum()}
    Missing fraction: {(~mask).sum()/len(mask):.2%}
    
    E observed: {mask[:N_e].sum()}/{N_e}
    I observed: {mask[N_e:].sum()}/{len(mask)-N_e}
    """
    
    ax.text(1.2, 0.5, stats_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='center', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved observed vs full comparison to: {save_path}")
    
    return fig


def main():
    parser = argparse.ArgumentParser(
        description='Visualize MAT-SNN simulation results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/visualize_simulation.py benchmark_quick/rs_0.70_miss_0.00_rep_0
  python scripts/visualize_simulation.py benchmark_quick/rs_1.00_miss_0.30_rep_1 --save-dir figures
  python scripts/visualize_simulation.py benchmark_quick/rs_1.30_miss_0.60_rep_0 --show
        """
    )
    
    parser.add_argument('sim_dir', type=str,
                       help='Path to simulation directory')
    parser.add_argument('--save-dir', type=str, default=None,
                       help='Directory to save figures (default: same as sim_dir)')
    parser.add_argument('--show', action='store_true',
                       help='Show plots interactively')
    parser.add_argument('--dpi', type=int, default=300,
                       help='DPI for saved figures (default: 300)')
    
    args = parser.parse_args()
    
    # Load data
    try:
        data = load_simulation_data(args.sim_dir)
    except Exception as e:
        print(f"Error loading data: {e}")
        return 1
    
    # Determine save directory
    if args.save_dir:
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    else:
        save_dir = Path(args.sim_dir)
    
    sim_name = Path(args.sim_dir).name
    
    # Create comprehensive visualization
    print("\nCreating comprehensive visualization...")
    fig1 = create_comprehensive_visualization(
        data,
        save_path=str(save_dir / f'{sim_name}_comprehensive.png')
    )
    
    # Create observed vs full comparison
    if data['mask'] is not None:
        print("\nCreating observed vs full network comparison...")
        fig2 = plot_observed_vs_full(
            data,
            save_path=str(save_dir / f'{sim_name}_observed_vs_full.png')
        )
    
    print("\n" + "="*70)
    print("VISUALIZATION COMPLETE")
    print("="*70)
    print(f"Figures saved to: {save_dir}")
    
    if args.show:
        print("\nShowing plots...")
        plt.show()
    else:
        print("\nUse --show flag to display plots interactively")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())