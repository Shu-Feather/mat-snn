"""
Spike raster plotting utilities.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional, Tuple


def plot_spike_raster(
    spike_times: List[np.ndarray],
    N_e: Optional[int] = None,
    t_range: Optional[Tuple[float, float]] = None,
    max_neurons: int = 200,
    figsize: Tuple[float, float] = (14, 8),
    markersize: float = 1.0,
    colors: Optional[Tuple[str, str]] = None,
    ax: Optional[plt.Axes] = None,
    title: str = "Spike Raster",
    downsample_time: bool = True,  # 新增：时间下采样
    max_spikes_per_neuron: int = 10000,  # 新增：每个神经元最多显示的 spikes
) -> plt.Figure:
    """
    Plot spike raster.
    
    Args:
        spike_times: List of spike time arrays (one per neuron)
        N_e: Number of excitatory neurons (for coloring)
        t_range: Time range to plot (t_min, t_max) in ms
        max_neurons: Maximum number of neurons to plot
        figsize: Figure size
        markersize: Size of spike markers
        colors: (exc_color, inh_color) tuple
        ax: Matplotlib axes (creates new if None)
        title: Plot title
        downsample_time: If True, downsample spikes in long simulations
        max_spikes_per_neuron: Maximum spikes to plot per neuron
    
    Returns:
        Figure object
    """
    if colors is None:
        colors = ('blue', 'red')
    
    N = len(spike_times)
    
    if N_e is None:
        N_e = N  # Assume all excitatory
    
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Determine time range
    if t_range is None:
        all_times = np.concatenate([t for t in spike_times if len(t) > 0])
        if len(all_times) > 0:
            t_min, t_max = all_times.min(), all_times.max()
        else:
            t_min, t_max = 0, 1000
    else:
        t_min, t_max = t_range
    
    time_window = t_max - t_min
    
    # Adaptive marker size based on time window
    if time_window > 10000:  # > 10 seconds
        markersize = 0.5
    elif time_window > 5000:  # > 5 seconds
        markersize = 0.8
    else:
        markersize = 1.0
    
    # Determine neurons to plot (stratified sampling)
    if N > max_neurons:
        # Sample more from excitatory (proportional to population size)
        n_plot_exc = int(max_neurons * N_e / N)
        n_plot_inh = max_neurons - n_plot_exc
        
        # Stratified sampling
        exc_indices = np.linspace(0, N_e - 1, n_plot_exc, dtype=int)
        inh_indices = np.linspace(N_e, N - 1, n_plot_inh, dtype=int)
        
        neurons_to_plot = np.concatenate([exc_indices, inh_indices])
    else:
        neurons_to_plot = np.arange(N)
    
    # Plot excitatory neurons
    exc_count = 0
    for i in neurons_to_plot:
        if i >= N_e:
            continue
        
        times = spike_times[i]
        times = times[(times >= t_min) & (times <= t_max)]
        
        # Downsample if too many spikes
        if len(times) > max_spikes_per_neuron:
            indices = np.linspace(0, len(times) - 1, max_spikes_per_neuron, dtype=int)
            times = times[indices]
        
        if len(times) > 0:
            # Use actual index for y-position
            y_pos = np.ones_like(times) * i
            ax.plot(times, y_pos, '|', 
                   color=colors[0], markersize=markersize, 
                   markeredgewidth=0.5, alpha=0.8)
        
        exc_count += 1
    
    # Plot inhibitory neurons
    inh_count = 0
    for i in neurons_to_plot:
        if i < N_e:
            continue
        
        times = spike_times[i]
        times = times[(times >= t_min) & (times <= t_max)]
        
        # Downsample if too many spikes
        if len(times) > max_spikes_per_neuron:
            indices = np.linspace(0, len(times) - 1, max_spikes_per_neuron, dtype=int)
            times = times[indices]
        
        if len(times) > 0:
            y_pos = np.ones_like(times) * i
            ax.plot(times, y_pos, '|',
                   color=colors[1], markersize=markersize,
                   markeredgewidth=0.5, alpha=0.8)
        
        inh_count += 1
    
    # Set limits
    ax.set_xlim([t_min, t_max])
    
    # Y-axis limits (show actual neuron indices)
    if len(neurons_to_plot) > 0:
        ax.set_ylim([neurons_to_plot.min() - 1, neurons_to_plot.max() + 1])
    else:
        ax.set_ylim([0, N])
    
    # Add separator line between E and I
    if N_e < N and N_e in neurons_to_plot:
        ax.axhline(N_e - 0.5, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    
    # Labels
    ax.set_xlabel('Time (ms)', fontsize=12)
    ax.set_ylabel('Neuron Index', fontsize=12)
    ax.set_title(title, fontsize=13)
    
    # Add legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='|', color='w', markerfacecolor=colors[0],
               markersize=10, label=f'Excitatory (showing {exc_count}/{N_e})'),
    ]
    if inh_count > 0:
        legend_elements.append(
            Line2D([0], [0], marker='|', color='w', markerfacecolor=colors[1],
                   markersize=10, label=f'Inhibitory (showing {inh_count}/{N - N_e})')
        )
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9)
    
    # Grid
    ax.grid(alpha=0.3, axis='x')
    
    # Add info text if downsampling
    if N > max_neurons or time_window > 10000:
        info_text = []
        if N > max_neurons:
            info_text.append(f'Showing {len(neurons_to_plot)}/{N} neurons (stratified sampling)')
        if time_window > 10000:
            info_text.append(f'Time window: {time_window/1000:.1f}s (markers may be small)')
        
        ax.text(0.02, 0.02, '\n'.join(info_text), transform=ax.transAxes,
                fontsize=8, verticalalignment='bottom',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))
    
    return fig


def plot_spike_histogram(
    spike_times: List[np.ndarray],
    bin_size: float = 10.0,
    t_range: Optional[Tuple[float, float]] = None,
    figsize: Tuple[float, float] = (12, 4),
    ax: Optional[plt.Axes] = None,
    title: str = "Spike Histogram",
) -> plt.Figure:
    """
    Plot spike count histogram over time.
    
    Args:
        spike_times: List of spike time arrays
        bin_size: Bin size in ms
        t_range: Time range to plot
        figsize: Figure size
        ax: Matplotlib axes
        title: Plot title
    
    Returns:
        Figure object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Concatenate all spike times
    all_times = np.concatenate([t for t in spike_times if len(t) > 0])
    
    if len(all_times) == 0:
        ax.text(0.5, 0.5, 'No spikes', ha='center', va='center',
               transform=ax.transAxes)
        return fig
    
    if t_range is None:
        t_min, t_max = all_times.min(), all_times.max()
    else:
        t_min, t_max = t_range
        all_times = all_times[(all_times >= t_min) & (all_times <= t_max)]
    
    # Adaptive bin size for very long simulations
    time_window = t_max - t_min
    if time_window > 10000:  # > 10 seconds
        bin_size = max(bin_size, time_window / 500)  # At most 500 bins
    
    # Create histogram
    bins = np.arange(t_min, t_max + bin_size, bin_size)
    counts, edges = np.histogram(all_times, bins=bins)
    
    # Convert to rate (spikes/s/neuron)
    N = len(spike_times)
    bin_time_s = bin_size / 1000.0
    rates = counts / (N * bin_time_s)
    
    # Plot
    bin_centers = (edges[:-1] + edges[1:]) / 2
    ax.bar(bin_centers, rates, width=bin_size * 0.8, 
          edgecolor='black', alpha=0.7, color='steelblue', linewidth=0.5)
    
    ax.set_xlabel('Time (ms)', fontsize=12)
    ax.set_ylabel('Population Rate (Hz)', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.grid(alpha=0.3, axis='y')
    
    # Add statistics
    stats_text = f'Mean: {rates.mean():.2f} Hz\nStd: {rates.std():.2f} Hz'
    ax.text(0.98, 0.98, stats_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    return fig