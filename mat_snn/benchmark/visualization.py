"""
Visualization utilities for benchmark results.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from typing import Dict, Optional, Tuple, List
from pathlib import Path


def plot_metrics_heatmap(
    r_values: np.ndarray,
    m_values: np.ndarray,
    metric_grid: np.ndarray,
    metric_name: str = 'Δ',
    title: Optional[str] = None,
    cmap: str = 'viridis',
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (8, 6),
) -> plt.Figure:
    """
    Plot (r, m) heatmap for a metric.
    
    Args:
        r_values: Array of recurrent strength values
        m_values: Array of missing fraction values
        metric_grid: [len(r_values), len(m_values)] metric values
        metric_name: Name of metric for labeling
        title: Plot title
        cmap: Colormap name
        vmin, vmax: Color scale limits
        save_path: If provided, save figure to this path
        figsize: Figure size
    
    Returns:
        Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap
    im = ax.imshow(
        metric_grid,
        aspect='auto',
        origin='lower',
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extent=[m_values.min(), m_values.max(), r_values.min(), r_values.max()],
    )
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(metric_name, fontsize=12)
    
    # Labels
    ax.set_xlabel('Missing Fraction (m)', fontsize=12)
    ax.set_ylabel('Recurrent Strength (r)', fontsize=12)
    
    if title is None:
        title = f'{metric_name}(r, m) Heatmap'
    ax.set_title(title, fontsize=14)
    
    # Grid
    ax.grid(alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_metrics_curves(
    results: Dict,
    metric_name: str = 'delta',
    plot_type: str = 'both',  # 'r_slice', 'm_slice', or 'both'
    fixed_r: float = 1.0,
    fixed_m: float = 0.0,
    save_dir: Optional[str] = None,
    figsize: Tuple[float, float] = (12, 5),
) -> plt.Figure:
    """
    Plot metric curves: Δ vs r (fixed m) and Δ vs m (fixed r).
    
    Args:
        results: Output from evaluate_on_benchmark
        metric_name: Metric to plot
        plot_type: 'r_slice' (fix m, vary r), 'm_slice' (fix r, vary m), or 'both'
        fixed_r: Fixed r value for m_slice
        fixed_m: Fixed m value for r_slice
        save_dir: Directory to save figures
        figsize: Figure size
    
    Returns:
        Figure object
    """
    from .eval_circuit import create_metrics_heatmap_data
    
    # Extract data
    r_values, m_values, metric_grid = create_metrics_heatmap_data(
        results, metric_name
    )
    
    if plot_type == 'both':
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    else:
        fig, ax = plt.subplots(figsize=(6, 5))
    
    # Plot r-slice (fixed m, vary r)
    if plot_type in ['r_slice', 'both']:
        # Find closest m value
        m_idx = np.argmin(np.abs(m_values - fixed_m))
        actual_m = m_values[m_idx]
        
        metric_vs_r = metric_grid[:, m_idx]
        
        ax_plot = ax1 if plot_type == 'both' else ax
        ax_plot.plot(r_values, metric_vs_r, 'o-', linewidth=2, markersize=6)
        ax_plot.set_xlabel('Recurrent Strength (r)', fontsize=12)
        ax_plot.set_ylabel(metric_name, fontsize=12)
        ax_plot.set_title(f'{metric_name} vs r (m = {actual_m:.2f})', fontsize=13)
        ax_plot.grid(alpha=0.3)
    
    # Plot m-slice (fixed r, vary m)
    if plot_type in ['m_slice', 'both']:
        # Find closest r value
        r_idx = np.argmin(np.abs(r_values - fixed_r))
        actual_r = r_values[r_idx]
        
        metric_vs_m = metric_grid[r_idx, :]
        
        ax_plot = ax2 if plot_type == 'both' else ax
        ax_plot.plot(m_values, metric_vs_m, 'o-', linewidth=2, markersize=6, color='C1')
        ax_plot.set_xlabel('Missing Fraction (m)', fontsize=12)
        ax_plot.set_ylabel(metric_name, fontsize=12)
        ax_plot.set_title(f'{metric_name} vs m (r = {actual_r:.2f})', fontsize=13)
        ax_plot.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_dir is not None:
        save_path = Path(save_dir) / f'{metric_name}_curves_{plot_type}.png'
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_bias_variance_decomposition(
    results: Dict,
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (15, 5),
) -> plt.Figure:
    """
    Plot bias-variance decomposition: Δ_b, Δ_v, and θ_b heatmaps.
    
    Args:
        results: Output from evaluate_on_benchmark (with bias-variance)
        save_path: If provided, save figure
        figsize: Figure size
    
    Returns:
        Figure object
    """
    from .eval_circuit import create_metrics_heatmap_data
    
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    metrics = ['delta_b', 'delta_v', 'theta_b']
    titles = ['Bias Error (Δ_b)', 'Variance Error (Δ_v)', 'Bias Angle (θ_b)']
    cmaps = ['Reds', 'Blues', 'RdYlGn_r']
    
    for ax, metric, title, cmap in zip(axes, metrics, titles, cmaps):
        r_values, m_values, metric_grid = create_metrics_heatmap_data(
            results, metric
        )
        
        im = ax.imshow(
            metric_grid,
            aspect='auto',
            origin='lower',
            cmap=cmap,
            extent=[m_values.min(), m_values.max(), r_values.min(), r_values.max()],
        )
        
        ax.set_xlabel('Missing Fraction (m)', fontsize=11)
        ax.set_ylabel('Recurrent Strength (r)', fontsize=11)
        ax.set_title(title, fontsize=12)
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.ax.tick_params(labelsize=9)
    
    plt.tight_layout()
    
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_comprehensive_summary(
    results: Dict,
    save_dir: str,
    algorithm_name: str = 'Algorithm',
) -> None:
    """
    Generate comprehensive visualization suite for benchmark results.
    
    Creates:
        1. Main metrics heatmaps (Δ, AUC, SignAcc)
        2. Bias-variance decomposition (if available)
        3. Metric curves (slices)
        4. Summary statistics table
    
    Args:
        results: Output from evaluate_on_benchmark
        save_dir: Directory to save all plots
        algorithm_name: Name of algorithm for titles
    """
    from .eval_circuit import create_metrics_heatmap_data
    
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Generating comprehensive visualization suite...")
    print(f"Output directory: {save_dir}")
    
    # 1. Main metrics heatmaps
    main_metrics = [
        ('delta', 'Δ (Normalized Error)', 'Reds'),
        ('roc_auc', 'ROC-AUC', 'RdYlGn'),
        ('sign_accuracy', 'Sign Accuracy', 'RdYlGn'),
    ]
    
    for metric_key, metric_label, cmap in main_metrics:
        r_vals, m_vals, grid = create_metrics_heatmap_data(results, metric_key)
        
        fig = plot_metrics_heatmap(
            r_vals, m_vals, grid,
            metric_name=metric_label,
            title=f'{algorithm_name}: {metric_label}(r, m)',
            cmap=cmap,
            save_path=str(save_dir / f'{metric_key}_heatmap.png'),
        )
        plt.close(fig)
        print(f"  ✓ Saved {metric_key}_heatmap.png")
    
    # 2. Bias-variance decomposition (if available)
    individual_results = results.get('individual_results', [])
    if len(individual_results) > 0 and individual_results[0].get('has_bias_variance', False):
        fig = plot_bias_variance_decomposition(
            results,
            save_path=str(save_dir / 'bias_variance_decomposition.png'),
        )
        plt.close(fig)
        print(f"  ✓ Saved bias_variance_decomposition.png")
    
    # 3. Metric curves (slices at r=1.0 and m=0.0)
    for metric_key, metric_label, _ in main_metrics:
        # r-slice (vary r at m=0)
        fig = plot_metrics_curves(
            results,
            metric_name=metric_key,
            plot_type='r_slice',
            fixed_m=0.0,
            save_dir=str(save_dir),
        )
        plt.close(fig)
        
        # m-slice (vary m at r=1.0)
        fig = plot_metrics_curves(
            results,
            metric_name=metric_key,
            plot_type='m_slice',
            fixed_r=1.0,
            save_dir=str(save_dir),
        )
        plt.close(fig)
    
    print(f"  ✓ Saved metric curves")
    
    # 4. Summary statistics table
    summary_stats = generate_summary_table(results)
    summary_path = save_dir / 'summary_statistics.txt'
    with open(summary_path, 'w') as f:
        f.write(summary_stats)
    print(f"  ✓ Saved summary_statistics.txt")
    
    # 5. Multi-panel overview
    fig = create_overview_panel(results, algorithm_name)
    fig.savefig(save_dir / 'overview_panel.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ Saved overview_panel.png")
    
    print(f"\nVisualization complete!")


def create_overview_panel(
    results: Dict,
    algorithm_name: str = 'Algorithm',
) -> plt.Figure:
    """
    Create a multi-panel overview figure.
    
    Args:
        results: Evaluation results
        algorithm_name: Algorithm name for title
    
    Returns:
        Figure with 2x3 panel layout
    """
    from .eval_circuit import create_metrics_heatmap_data
    
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # Panel 1: Δ heatmap
    ax1 = fig.add_subplot(gs[0, 0])
    r_vals, m_vals, delta_grid = create_metrics_heatmap_data(results, 'delta')
    im1 = ax1.imshow(
        delta_grid, aspect='auto', origin='lower', cmap='Reds',
        extent=[m_vals.min(), m_vals.max(), r_vals.min(), r_vals.max()],
    )
    ax1.set_xlabel('Missing Fraction (m)')
    ax1.set_ylabel('Recurrent Strength (r)')
    ax1.set_title('(A) Δ(r, m)')
    plt.colorbar(im1, ax=ax1, label='Δ')
    
    # Panel 2: ROC-AUC heatmap
    ax2 = fig.add_subplot(gs[0, 1])
    _, _, auc_grid = create_metrics_heatmap_data(results, 'roc_auc')
    im2 = ax2.imshow(
        auc_grid, aspect='auto', origin='lower', cmap='RdYlGn',
        extent=[m_vals.min(), m_vals.max(), r_vals.min(), r_vals.max()],
        vmin=0.5, vmax=1.0,
    )
    ax2.set_xlabel('Missing Fraction (m)')
    ax2.set_ylabel('Recurrent Strength (r)')
    ax2.set_title('(B) ROC-AUC(r, m)')
    plt.colorbar(im2, ax=ax2, label='AUC')
    
    # Panel 3: Sign accuracy heatmap
    ax3 = fig.add_subplot(gs[0, 2])
    _, _, sign_grid = create_metrics_heatmap_data(results, 'sign_accuracy')
    im3 = ax3.imshow(
        sign_grid, aspect='auto', origin='lower', cmap='RdYlGn',
        extent=[m_vals.min(), m_vals.max(), r_vals.min(), r_vals.max()],
        vmin=0.5, vmax=1.0,
    )
    ax3.set_xlabel('Missing Fraction (m)')
    ax3.set_ylabel('Recurrent Strength (r)')
    ax3.set_title('(C) Sign Accuracy(r, m)')
    plt.colorbar(im3, ax=ax3, label='Accuracy')
    
    # Panel 4: Δ vs r (m=0)
    ax4 = fig.add_subplot(gs[1, 0])
    m_idx = np.argmin(np.abs(m_vals - 0.0))
    delta_vs_r = delta_grid[:, m_idx]
    ax4.plot(r_vals, delta_vs_r, 'o-', linewidth=2, markersize=6, color='C3')
    ax4.set_xlabel('Recurrent Strength (r)')
    ax4.set_ylabel('Δ')
    ax4.set_title(f'(D) Δ vs r (m = {m_vals[m_idx]:.2f})')
    ax4.grid(alpha=0.3)
    
    # Panel 5: Δ vs m (r=1.0)
    ax5 = fig.add_subplot(gs[1, 1])
    r_idx = np.argmin(np.abs(r_vals - 1.0))
    delta_vs_m = delta_grid[r_idx, :]
    ax5.plot(m_vals, delta_vs_m, 'o-', linewidth=2, markersize=6, color='C0')
    ax5.set_xlabel('Missing Fraction (m)')
    ax5.set_ylabel('Δ')
    ax5.set_title(f'(E) Δ vs m (r = {r_vals[r_idx]:.2f})')
    ax5.grid(alpha=0.3)
    
    # Panel 6: Bias-variance (if available)
    ax6 = fig.add_subplot(gs[1, 2])
    individual_results = results.get('individual_results', [])
    if len(individual_results) > 0 and individual_results[0].get('has_bias_variance', False):
        _, _, delta_b_grid = create_metrics_heatmap_data(results, 'delta_b')
        _, _, delta_v_grid = create_metrics_heatmap_data(results, 'delta_v')
        
        # Plot bias and variance at m=0 as function of r
        ax6.plot(r_vals, delta_b_grid[:, m_idx], 'o-', label='Δ_b (bias)', linewidth=2)
        ax6.plot(r_vals, delta_v_grid[:, m_idx], 's-', label='Δ_v (variance)', linewidth=2)
        ax6.set_xlabel('Recurrent Strength (r)')
        ax6.set_ylabel('Error Component')
        ax6.set_title(f'(F) Bias-Variance (m = {m_vals[m_idx]:.2f})')
        ax6.legend()
        ax6.grid(alpha=0.3)
    else:
        # Show correlation metrics instead
        _, _, spearman_grid = create_metrics_heatmap_data(results, 'spearman_rho')
        ax6.plot(m_vals, spearman_grid[r_idx, :], 'o-', linewidth=2, color='C2')
        ax6.set_xlabel('Missing Fraction (m)')
        ax6.set_ylabel('Spearman ρ')
        ax6.set_title(f'(F) Correlation vs m (r = {r_vals[r_idx]:.2f})')
        ax6.grid(alpha=0.3)
    
    fig.suptitle(f'{algorithm_name} - Comprehensive Benchmark Results', 
                 fontsize=16, fontweight='bold')
    
    return fig


def generate_summary_table(results: Dict) -> str:
    """
    Generate summary statistics table as formatted string.
    
    Args:
        results: Evaluation results
    
    Returns:
        Formatted string with summary statistics
    """
    summary_by_condition = results.get('summary_by_condition', {})
    
    if len(summary_by_condition) == 0:
        return "No summary statistics available."
    
    lines = []
    lines.append("=" * 80)
    lines.append("BENCHMARK SUMMARY STATISTICS")
    lines.append("=" * 80)
    lines.append("")
    
    # Overall statistics
    individual_results = results.get('individual_results', [])
    if len(individual_results) > 0:
        lines.append(f"Total simulations evaluated: {len(individual_results)}")
        lines.append("")
        
        # Aggregate across all conditions
        all_deltas = [r['delta'] for r in individual_results if 'delta' in r and not np.isnan(r['delta'])]
        all_aucs = [r['roc_auc'] for r in individual_results if 'roc_auc' in r and not np.isnan(r['roc_auc'])]
        all_signs = [r['sign_accuracy'] for r in individual_results if 'sign_accuracy' in r and not np.isnan(r['sign_accuracy'])]
        
        lines.append("Overall Performance (across all conditions):")
        lines.append(f"  Δ (mean ± std):          {np.mean(all_deltas):.4f} ± {np.std(all_deltas):.4f}")
        lines.append(f"  ROC-AUC (mean ± std):    {np.mean(all_aucs):.4f} ± {np.std(all_aucs):.4f}")
        lines.append(f"  Sign Acc (mean ± std):   {np.mean(all_signs):.4f} ± {np.std(all_signs):.4f}")
        lines.append("")
    
    # Per-condition breakdown
    lines.append("Per-Condition Breakdown:")
    lines.append("-" * 80)
    lines.append(f"{'Condition':<20} {'Δ (mean)':<12} {'AUC (mean)':<12} {'SignAcc':<12} {'N':<6}")
    lines.append("-" * 80)
    
    for condition_key in sorted(summary_by_condition.keys()):
        cond = summary_by_condition[condition_key]
        r = cond.get('r_scale', np.nan)
        m = cond.get('missing_frac', np.nan)
        delta = cond.get('delta_mean', np.nan)
        auc = cond.get('roc_auc_mean', np.nan)
        sign = cond.get('sign_accuracy_mean', np.nan)
        n = cond.get('n_simulations', 0)
        
        cond_str = f"r={r:.2f}, m={m:.2f}"
        lines.append(f"{cond_str:<20} {delta:<12.4f} {auc:<12.4f} {sign:<12.4f} {n:<6d}")
    
    lines.append("-" * 80)
    lines.append("")
    
    # Bias-variance statistics (if available)
    if len(individual_results) > 0 and individual_results[0].get('has_bias_variance', False):
        lines.append("Bias-Variance Decomposition (selected conditions):")
        lines.append("-" * 80)
        lines.append(f"{'Condition':<20} {'Δ_b':<12} {'Δ_v':<12} {'θ_b':<12}")
        lines.append("-" * 80)
        
        for condition_key in sorted(summary_by_condition.keys())[:10]:  # Show first 10
            cond = summary_by_condition[condition_key]
            r = cond.get('r_scale', np.nan)
            m = cond.get('missing_frac', np.nan)
            delta_b = cond.get('delta_b_mean', np.nan)
            delta_v = cond.get('delta_v_mean', np.nan)
            theta_b = cond.get('theta_b_mean', np.nan)
            
            cond_str = f"r={r:.2f}, m={m:.2f}"
            lines.append(f"{cond_str:<20} {delta_b:<12.4f} {delta_v:<12.4f} {theta_b:<12.4f}")
        
        lines.append("-" * 80)
        lines.append("")
    
    lines.append("=" * 80)
    
    return "\n".join(lines)