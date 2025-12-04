"""
Summary statistics plotting.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple


def plot_rate_distribution(
    firing_rates: np.ndarray,
    N_e: Optional[int] = None,
    bins: int = 30,
    figsize: Tuple[float, float] = (10, 6),
    title: str = "Firing Rate Distribution",
) -> plt.Figure:
    """
    Plot firing rate distribution for E/I populations.
    
    Args:
        firing_rates: Array of firing rates [N]
        N_e: Number of excitatory neurons
        bins: Number of histogram bins
        figsize: Figure size
        title: Plot title
    
    Returns:
        Figure object
    """
    fig, axes = plt.subplots(1, 2 if N_e else 1, figsize=figsize)
    
    if N_e is None:
        N_e = len(firing_rates)
        axes = [axes]
    elif not isinstance(axes, np.ndarray):
        axes = [axes]
    
    # Excitatory
    rates_exc = firing_rates[:N_e]
    axes[0].hist(rates_exc, bins=bins, alpha=0.7, color='blue',
                edgecolor='black', label='Excitatory')
    axes[0].axvline(rates_exc.mean(), color='darkblue', linestyle='--',
                   linewidth=2, label=f'Mean: {rates_exc.mean():.2f} Hz')
    axes[0].set_xlabel('Firing Rate (Hz)', fontsize=12)
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].set_title('Excitatory Neurons', fontsize=13)
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Inhibitory
    if len(axes) > 1 and len(firing_rates) > N_e:
        rates_inh = firing_rates[N_e:]
        axes[1].hist(rates_inh, bins=bins // 2, alpha=0.7, color='red',
                    edgecolor='black', label='Inhibitory')
        axes[1].axvline(rates_inh.mean(), color='darkred', linestyle='--',
                       linewidth=2, label=f'Mean: {rates_inh.mean():.2f} Hz')
        axes[1].set_xlabel('Firing Rate (Hz)', fontsize=12)
        axes[1].set_ylabel('Count', fontsize=12)
        axes[1].set_title('Inhibitory Neurons', fontsize=13)
        axes[1].legend()
        axes[1].grid(alpha=0.3)
    
    fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    
    return fig


def plot_lv_distribution(
    lv_values: np.ndarray,
    N_e: Optional[int] = None,
    bins: int = 30,
    figsize: Tuple[float, float] = (10, 6),
    title: str = "Local Variation (Lv) Distribution",
) -> plt.Figure:
    """
    Plot Lv distribution for E/I populations.
    
    Args:
        lv_values: Array of Lv values [N]
        N_e: Number of excitatory neurons
        bins: Number of histogram bins
        figsize: Figure size
        title: Plot title
    
    Returns:
        Figure object
    """
    fig, axes = plt.subplots(1, 2 if N_e else 1, figsize=figsize)
    
    if N_e is None:
        N_e = len(lv_values)
        axes = [axes]
    elif not isinstance(axes, np.ndarray):
        axes = [axes]
    
    # Excitatory
    lv_exc = lv_values[:N_e]
    lv_exc_valid = lv_exc[~np.isnan(lv_exc)]
    
    if len(lv_exc_valid) > 0:
        axes[0].hist(lv_exc_valid, bins=bins, alpha=0.7, color='blue',
                    edgecolor='black', label='Excitatory')
        axes[0].axvline(lv_exc_valid.mean(), color='darkblue', linestyle='--',
                       linewidth=2, label=f'Mean: {lv_exc_valid.mean():.3f}')
        axes[0].set_xlabel('Lv', fontsize=12)
        axes[0].set_ylabel('Count', fontsize=12)
        axes[0].set_title('Excitatory Neurons', fontsize=13)
        axes[0].legend()
        axes[0].grid(alpha=0.3)
    
    # Inhibitory
    if len(axes) > 1 and len(lv_values) > N_e:
        lv_inh = lv_values[N_e:]
        lv_inh_valid = lv_inh[~np.isnan(lv_inh)]
        
        if len(lv_inh_valid) > 0:
            axes[1].hist(lv_inh_valid, bins=bins // 2, alpha=0.7, color='red',
                        edgecolor='black', label='Inhibitory')
            axes[1].axvline(lv_inh_valid.mean(), color='darkred', linestyle='--',
                           linewidth=2, label=f'Mean: {lv_inh_valid.mean():.3f}')
            axes[1].set_xlabel('Lv', fontsize=12)
            axes[1].set_ylabel('Count', fontsize=12)
            axes[1].set_title('Inhibitory Neurons', fontsize=13)
            axes[1].legend()
            axes[1].grid(alpha=0.3)
    
    fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    
    return fig


def plot_network_summary(
    firing_rates: np.ndarray,
    lv_values: np.ndarray,
    spike_times: list,
    N_e: int,
    t_range: Optional[Tuple[float, float]] = None,
    figsize: Tuple[float, float] = (16, 10),
) -> plt.Figure:
    """
    Comprehensive network summary plot.
    
    Args:
        firing_rates: Firing rates [N]
        lv_values: Lv values [N]
        spike_times: List of spike time arrays
        N_e: Number of excitatory neurons
        t_range: Time range for raster
        figsize: Figure size
    
    Returns:
        Figure object
    """
    from .raster import plot_spike_raster, plot_spike_histogram
    
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Spike raster (top, full width)
    ax_raster = fig.add_subplot(gs[0, :])
    plot_spike_raster(spike_times, N_e=N_e, t_range=t_range, ax=ax_raster,
                     title="Spike Raster")
    
    # Spike histogram (middle, full width)
    ax_hist = fig.add_subplot(gs[1, :])
    plot_spike_histogram(spike_times, t_range=t_range, ax=ax_hist,
                        title="Population Activity")
    
    # Firing rate distributions (bottom left)
    ax_rate_exc = fig.add_subplot(gs[2, 0])
    rates_exc = firing_rates[:N_e]
    ax_rate_exc.hist(rates_exc, bins=30, alpha=0.7, color='blue', edgecolor='black')
    ax_rate_exc.axvline(rates_exc.mean(), color='darkblue', linestyle='--', linewidth=2)
    ax_rate_exc.set_xlabel('Firing Rate (Hz)')
    ax_rate_exc.set_ylabel('Count')
    ax_rate_exc.set_title(f'Excitatory FR (μ={rates_exc.mean():.2f} Hz)')
    ax_rate_exc.grid(alpha=0.3)
    
    # Lv distributions (bottom right)
    ax_lv_exc = fig.add_subplot(gs[2, 1])
    lv_exc = lv_values[:N_e]
    lv_exc_valid = lv_exc[~np.isnan(lv_exc)]
    if len(lv_exc_valid) > 0:
        ax_lv_exc.hist(lv_exc_valid, bins=30, alpha=0.7, color='blue', edgecolor='black')
        ax_lv_exc.axvline(lv_exc_valid.mean(), color='darkblue', linestyle='--', linewidth=2)
        ax_lv_exc.set_xlabel('Lv')
        ax_lv_exc.set_ylabel('Count')
        ax_lv_exc.set_title(f'Excitatory Lv (μ={lv_exc_valid.mean():.3f})')
        ax_lv_exc.grid(alpha=0.3)
    
    return fig