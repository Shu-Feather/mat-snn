"""
Statistical comparison tools for multiple inference methods.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


def load_multiple_evaluations(
    benchmark_dir: str,
    method_names: List[str],
) -> Dict[str, Dict]:
    """
    Load evaluation results for multiple methods.
    
    Args:
        benchmark_dir: Directory containing evaluation results
        method_names: List of method names (corresponding to eval_{name}.json files)
    
    Returns:
        Dictionary mapping method names to their results
    """
    benchmark_dir = Path(benchmark_dir)
    all_results = {}
    
    for method in method_names:
        result_file = benchmark_dir / f'eval_{method}.json'
        
        if not result_file.exists():
            print(f"Warning: {result_file} not found, skipping {method}")
            continue
        
        with open(result_file, 'r') as f:
            all_results[method] = json.load(f)
    
    return all_results


def create_comparison_dataframe(
    all_results: Dict[str, Dict],
    metrics: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Create DataFrame comparing methods across conditions.
    
    Args:
        all_results: Dictionary of evaluation results (from load_multiple_evaluations)
        metrics: List of metrics to include (default: main metrics)
    
    Returns:
        DataFrame with columns: method, r_scale, missing_frac, metric1, metric2, ...
    """
    if metrics is None:
        metrics = ['delta', 'roc_auc', 'pr_auc', 'sign_accuracy', 
                   'spearman_rho', 'pearson_r']
    
    rows = []
    
    for method_name, results in all_results.items():
        individual_results = results.get('individual_results', [])
        
        for result in individual_results:
            row = {
                'method': method_name,
                'r_scale': result.get('r_scale', np.nan),
                'missing_frac': result.get('missing_frac', np.nan),
            }
            
            # Add metrics
            for metric in metrics:
                row[metric] = result.get(metric, np.nan)
            
            # Add bias-variance if available
            if result.get('has_bias_variance', False):
                row['delta_b'] = result.get('delta_b', np.nan)
                row['delta_v'] = result.get('delta_v', np.nan)
                row['theta_b'] = result.get('theta_b', np.nan)
            
            rows.append(row)
    
    df = pd.DataFrame(rows)
    return df


def compute_method_rankings(
    df: pd.DataFrame,
    metric: str = 'delta',
    lower_is_better: bool = True,
) -> pd.DataFrame:
    """
    Rank methods by performance for each (r, m) condition.
    
    Args:
        df: Comparison DataFrame
        metric: Metric to rank by
        lower_is_better: If True, lower values are better (e.g., delta)
                        If False, higher values are better (e.g., AUC)
    
    Returns:
        DataFrame with rankings
    """
    # Group by condition
    grouped = df.groupby(['r_scale', 'missing_frac'])
    
    rankings = []
    
    for (r, m), group in grouped:
        # Sort by metric
        sorted_group = group.sort_values(metric, ascending=lower_is_better)
        
        # Assign ranks
        sorted_group['rank'] = range(1, len(sorted_group) + 1)
        sorted_group['r_scale'] = r
        sorted_group['missing_frac'] = m
        
        rankings.append(sorted_group[['method', 'r_scale', 'missing_frac', metric, 'rank']])
    
    ranking_df = pd.concat(rankings, ignore_index=True)
    return ranking_df


def statistical_comparison_table(
    df: pd.DataFrame,
    metric: str = 'delta',
    test: str = 'wilcoxon',
) -> pd.DataFrame:
    """
    Create pairwise statistical comparison table.
    
    Args:
        df: Comparison DataFrame
        metric: Metric to compare
        test: Statistical test ('wilcoxon', 'ttest', 'mannwhitney')
    
    Returns:
        DataFrame with pairwise p-values
    """
    methods = df['method'].unique()
    n_methods = len(methods)
    
    # Create p-value matrix
    pvalue_matrix = np.ones((n_methods, n_methods))
    
    for i, method_A in enumerate(methods):
        for j, method_B in enumerate(methods):
            if i >= j:
                continue
            
            # Get values for both methods (matched by condition)
            values_A = df[df['method'] == method_A].set_index(['r_scale', 'missing_frac'])[metric]
            values_B = df[df['method'] == method_B].set_index(['r_scale', 'missing_frac'])[metric]
            
            # Align by index (same conditions)
            aligned = pd.DataFrame({'A': values_A, 'B': values_B}).dropna()
            
            if len(aligned) < 3:
                pvalue = np.nan
            else:
                # Perform statistical test
                if test == 'wilcoxon':
                    _, pvalue = stats.wilcoxon(aligned['A'], aligned['B'])
                elif test == 'ttest':
                    _, pvalue = stats.ttest_rel(aligned['A'], aligned['B'])
                elif test == 'mannwhitney':
                    _, pvalue = stats.mannwhitneyu(aligned['A'], aligned['B'])
                else:
                    raise ValueError(f"Unknown test: {test}")
            
            pvalue_matrix[i, j] = pvalue
            pvalue_matrix[j, i] = pvalue
    
    # Create DataFrame
    pvalue_df = pd.DataFrame(
        pvalue_matrix,
        index=methods,
        columns=methods,
    )
    
    return pvalue_df


def plot_method_comparison(
    df: pd.DataFrame,
    metric: str = 'delta',
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (12, 8),
) -> plt.Figure:
    """
    Create comprehensive comparison visualization.
    
    Args:
        df: Comparison DataFrame
        metric: Metric to visualize
        save_path: Path to save figure
        figsize: Figure size
    
    Returns:
        Figure object
    """
    from mat_snn.benchmark.eval_circuit import create_metrics_heatmap_data
    
    methods = df['method'].unique()
    n_methods = len(methods)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, n_methods, figsize=figsize)
    
    if n_methods == 1:
        axes = axes.reshape(2, 1)
    
    # Row 1: Heatmaps
    for idx, method in enumerate(methods):
        method_df = df[df['method'] == method]
        
        # Pivot to get heatmap data
        pivot = method_df.pivot_table(
            values=metric,
            index='r_scale',
            columns='missing_frac',
            aggfunc='mean',
        )
        
        ax = axes[0, idx]
        sns.heatmap(
            pivot,
            ax=ax,
            cmap='RdYlGn_r' if metric == 'delta' else 'RdYlGn',
            annot=True,
            fmt='.3f',
            cbar_kws={'label': metric},
        )
        ax.set_title(f'{method}')
        ax.set_xlabel('Missing Fraction')
        ax.set_ylabel('Recurrent Strength')
    
    # Row 2: Box plots by condition
    for idx in range(n_methods):
        ax = axes[1, idx]
        
        # Group by missing fraction for this subplot
        df_plot = df.copy()
        
        if idx < n_methods:
            sns.boxplot(
                data=df_plot,
                x='missing_frac',
                y=metric,
                hue='method',
                ax=ax,
            )
            ax.set_xlabel('Missing Fraction')
            ax.set_ylabel(metric)
            ax.set_title(f'Distribution across r')
            
            if idx > 0:
                ax.get_legend().remove()
        else:
            ax.axis('off')
    
    plt.tight_layout()
    
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_performance_profile(
    df: pd.DataFrame,
    metric: str = 'delta',
    threshold_range: Optional[Tuple[float, float]] = None,
    n_points: int = 50,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot performance profile: fraction of conditions where metric < threshold.
    
    Similar to Dolan-Moré performance profiles for optimization benchmarks.
    
    Args:
        df: Comparison DataFrame
        metric: Metric to analyze
        threshold_range: (min, max) threshold range (auto-detect if None)
        n_points: Number of threshold points
        save_path: Path to save figure
    
    Returns:
        Figure object
    """
    methods = df['method'].unique()
    
    # Determine threshold range
    if threshold_range is None:
        all_values = df[metric].dropna()
        threshold_range = (all_values.min(), all_values.max())
    
    thresholds = np.linspace(threshold_range[0], threshold_range[1], n_points)
    
    # Compute performance profiles
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for method in methods:
        method_values = df[df['method'] == method][metric].dropna()
        
        # Fraction of conditions below threshold
        fractions = [np.mean(method_values <= t) for t in thresholds]
        
        ax.plot(thresholds, fractions, marker='o', markersize=3, label=method, linewidth=2)
    
    ax.set_xlabel(f'{metric} threshold', fontsize=12)
    ax.set_ylabel('Fraction of conditions solved', fontsize=12)
    ax.set_title(f'Performance Profile: {metric}', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim(threshold_range)
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def critical_difference_diagram(
    df: pd.DataFrame,
    metric: str = 'delta',
    lower_is_better: bool = True,
    alpha: float = 0.05,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Create critical difference diagram (Demšar, 2006).
    
    Shows average ranks and statistically indistinguishable groups.
    
    Args:
        df: Comparison DataFrame
        metric: Metric to analyze
        lower_is_better: Whether lower values are better
        alpha: Significance level
        save_path: Path to save figure
    
    Returns:
        Figure object
    """
    from scipy.stats import friedmanchisquare
    
    methods = df['method'].unique()
    n_methods = len(methods)
    
    # Compute ranks for each condition
    ranking_df = compute_method_rankings(df, metric, lower_is_better)
    
    # Average rank for each method
    avg_ranks = ranking_df.groupby('method')['rank'].mean().sort_values()
    
    # Friedman test
    # Reshape data for Friedman test
    conditions = df.groupby(['r_scale', 'missing_frac']).groups.keys()
    n_conditions = len(conditions)
    
    rank_matrix = []
    for cond in conditions:
        r, m = cond
        cond_df = ranking_df[(ranking_df['r_scale'] == r) & 
                              (ranking_df['missing_frac'] == m)]
        rank_row = [cond_df[cond_df['method'] == method]['rank'].values[0] 
                    if method in cond_df['method'].values else np.nan
                    for method in methods]
        rank_matrix.append(rank_row)
    
    rank_matrix = np.array(rank_matrix)
    
    # Friedman test
    if n_conditions > 2 and n_methods > 2:
        stat, pvalue = friedmanchisquare(*[rank_matrix[:, i] for i in range(n_methods)])
        friedman_significant = pvalue < alpha
    else:
        friedman_significant = False
        pvalue = np.nan
    
    # Critical difference (Nemenyi post-hoc test)
    # CD = q_α * sqrt(k(k+1)/(6N))
    # where k = number of methods, N = number of datasets
    from scipy.stats import studentized_range
    
    q_alpha = studentized_range.ppf(1 - alpha, n_methods, np.inf) / np.sqrt(2)
    cd = q_alpha * np.sqrt(n_methods * (n_methods + 1) / (6 * n_conditions))
    
    # Create diagram
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot average ranks
    y_positions = np.arange(len(avg_ranks))
    ax.barh(y_positions, avg_ranks.values, alpha=0.6)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(avg_ranks.index)
    ax.set_xlabel('Average Rank', fontsize=12)
    ax.set_title(f'Critical Difference Diagram: {metric}\n'
                 f'CD = {cd:.3f} (α={alpha})', fontsize=14)
    ax.invert_xaxis()  # Lower rank on right
    
    # Add critical difference bars
    sorted_methods = avg_ranks.index.tolist()
    sorted_ranks = avg_ranks.values
    
    # Find non-significantly different groups
    for i, (method_i, rank_i) in enumerate(zip(sorted_methods, sorted_ranks)):
        for j in range(i + 1, len(sorted_methods)):
            method_j = sorted_methods[j]
            rank_j = sorted_ranks[j]
            
            if abs(rank_i - rank_j) < cd:
                # Draw connection line
                y_mid = (i + j) / 2
                ax.plot([rank_i, rank_j], [i, j], 'k-', alpha=0.3, linewidth=1)
    
    # Add Friedman test result
    if not np.isnan(pvalue):
        ax.text(
            0.98, 0.98,
            f'Friedman test: p={pvalue:.4f}' + ('\n(significant)' if friedman_significant else '\n(not significant)'),
            transform=ax.transAxes,
            ha='right', va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
        )
    
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def generate_comparison_report(
    all_results: Dict[str, Dict],
    output_dir: str,
    metrics: Optional[List[str]] = None,
) -> None:
    """
    Generate comprehensive comparison report.
    
    Creates:
        - Comparison DataFrame (CSV)
        - Statistical comparison table (CSV)
        - Performance profile plots
        - Critical difference diagram
        - Summary statistics (TXT)
    
    Args:
        all_results: Dictionary of evaluation results
        output_dir: Directory to save report files
        metrics: List of metrics to analyze (default: main metrics)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Generating comparison report...")
    print(f"Output directory: {output_dir}")
    
    if metrics is None:
        metrics = ['delta', 'roc_auc', 'sign_accuracy', 'spearman_rho']
    
    # 1. Create comparison DataFrame
    print("\n1. Creating comparison DataFrame...")
    df = create_comparison_dataframe(all_results, metrics=metrics)
    df.to_csv(output_dir / 'comparison_data.csv', index=False)
    print(f"   Saved: comparison_data.csv ({len(df)} rows)")
    
    # 2. Statistical comparison tables
    print("\n2. Computing statistical comparisons...")
    for metric in metrics:
        print(f"   Metric: {metric}")
        
        # Pairwise tests
        pvalue_df = statistical_comparison_table(df, metric=metric, test='wilcoxon')
        pvalue_df.to_csv(output_dir / f'pvalues_{metric}.csv')
        
        # Rankings
        ranking_df = compute_method_rankings(
            df, metric=metric,
            lower_is_better=(metric == 'delta')
        )
        ranking_summary = ranking_df.groupby('method')['rank'].agg(['mean', 'std', 'median'])
        ranking_summary.to_csv(output_dir / f'rankings_{metric}.csv')
    
    # 3. Performance profiles
    print("\n3. Generating performance profiles...")
    for metric in metrics:
        fig = plot_performance_profile(
            df, metric=metric,
            save_path=str(output_dir / f'performance_profile_{metric}.png')
        )
        plt.close(fig)
        print(f"   Saved: performance_profile_{metric}.png")
    
    # 4. Critical difference diagrams
    print("\n4. Generating critical difference diagrams...")
    for metric in metrics:
        try:
            fig = critical_difference_diagram(
                df, metric=metric,
                lower_is_better=(metric == 'delta'),
                save_path=str(output_dir / f'critical_difference_{metric}.png')
            )
            plt.close(fig)
            print(f"   Saved: critical_difference_{metric}.png")
        except Exception as e:
            print(f"   Warning: Could not create CD diagram for {metric}: {e}")
    
    # 5. Method comparison plots
    print("\n5. Generating comparison plots...")
    for metric in metrics:
        try:
            fig = plot_method_comparison(
                df, metric=metric,
                save_path=str(output_dir / f'comparison_{metric}.png')
            )
            plt.close(fig)
            print(f"   Saved: comparison_{metric}.png")
        except Exception as e:
            print(f"   Warning: Could not create comparison plot for {metric}: {e}")
    
    # 6. Summary statistics
    print("\n6. Writing summary statistics...")
    summary_text = generate_summary_text(df, all_results, metrics)
    with open(output_dir / 'summary_report.txt', 'w') as f:
        f.write(summary_text)
    print(f"   Saved: summary_report.txt")
    
    print(f"\nComparison report complete!")
    print(f"All files saved to: {output_dir}")


def generate_summary_text(
    df: pd.DataFrame,
    all_results: Dict[str, Dict],
    metrics: List[str],
) -> str:
    """Generate summary statistics as formatted text."""
    lines = []
    
    lines.append("=" * 80)
    lines.append("METHOD COMPARISON SUMMARY")
    lines.append("=" * 80)
    lines.append("")
    
    methods = df['method'].unique()
    n_methods = len(methods)
    n_conditions = len(df.groupby(['r_scale', 'missing_frac']))
    
    lines.append(f"Number of methods: {n_methods}")
    lines.append(f"Methods: {', '.join(methods)}")
    lines.append(f"Number of conditions: {n_conditions}")
    lines.append(f"Metrics analyzed: {', '.join(metrics)}")
    lines.append("")
    
    # Overall performance summary
    lines.append("OVERALL PERFORMANCE")
    lines.append("-" * 80)
    
    for metric in metrics:
        lines.append(f"\n{metric.upper()}:")
        
        # Summary statistics per method
        summary = df.groupby('method')[metric].agg(['mean', 'std', 'median', 'min', 'max'])
        
        for method in summary.index:
            stats = summary.loc[method]
            lines.append(
                f"  {method:20s}: "
                f"mean={stats['mean']:7.4f}, "
                f"std={stats['std']:7.4f}, "
                f"median={stats['median']:7.4f}, "
                f"range=[{stats['min']:.4f}, {stats['max']:.4f}]"
            )
        
        # Best method (depends on metric)
        if metric == 'delta':
            best_method = summary['mean'].idxmin()
            lines.append(f"  → Best (lowest): {best_method}")
        else:
            best_method = summary['mean'].idxmax()
            lines.append(f"  → Best (highest): {best_method}")
    
    lines.append("")
    
    # Performance by condition category
    lines.append("PERFORMANCE BY CONDITION")
    lines.append("-" * 80)
    
    # Group by missing fraction
    lines.append("\nBy Missing Fraction:")
    for m in sorted(df['missing_frac'].unique()):
        lines.append(f"\n  m = {m:.2f}:")
        df_m = df[df['missing_frac'] == m]
        
        for metric in metrics[:2]:  # Show first 2 metrics to save space
            summary = df_m.groupby('method')[metric].mean()
            best = summary.idxmin() if metric == 'delta' else summary.idxmax()
            
            lines.append(f"    {metric}: best = {best} ({summary[best]:.4f})")
    
    # Group by recurrent strength
    lines.append("\nBy Recurrent Strength:")
    for r in sorted(df['r_scale'].unique()):
        lines.append(f"\n  r = {r:.2f}:")
        df_r = df[df['r_scale'] == r]
        
        for metric in metrics[:2]:
            summary = df_r.groupby('method')[metric].mean()
            best = summary.idxmin() if metric == 'delta' else summary.idxmax()
            
            lines.append(f"    {metric}: best = {best} ({summary[best]:.4f})")
    
    lines.append("")
    
    # Rankings
    lines.append("AVERAGE RANKINGS")
    lines.append("-" * 80)
    
    for metric in metrics:
        ranking_df = compute_method_rankings(
            df, metric=metric,
            lower_is_better=(metric == 'delta')
        )
        avg_ranks = ranking_df.groupby('method')['rank'].mean().sort_values()
        
        lines.append(f"\n{metric}:")
        for rank_idx, (method, avg_rank) in enumerate(avg_ranks.items(), 1):
            lines.append(f"  {rank_idx}. {method:20s}: {avg_rank:.2f}")
    
    lines.append("")
    
    # Bias-variance analysis (if available)
    if 'delta_b' in df.columns and 'delta_v' in df.columns:
        lines.append("BIAS-VARIANCE ANALYSIS")
        lines.append("-" * 80)
        
        for method in methods:
            df_method = df[df['method'] == method]
            
            delta_b_mean = df_method['delta_b'].mean()
            delta_v_mean = df_method['delta_v'].mean()
            theta_b_mean = df_method['theta_b'].mean()
            
            lines.append(f"\n{method}:")
            lines.append(f"  Δ_b (bias):      {delta_b_mean:.4f}")
            lines.append(f"  Δ_v (variance):  {delta_v_mean:.4f}")
            lines.append(f"  θ_b (bias angle): {theta_b_mean:.4f}")
            
            if theta_b_mean < 0.3:
                interpretation = "variance-dominated (collect more data)"
            elif theta_b_mean > 0.7:
                interpretation = "bias-dominated (improve method)"
            else:
                interpretation = "balanced bias-variance"
            
            lines.append(f"  Interpretation: {interpretation}")
        
        lines.append("")
    
    # Statistical significance
    lines.append("STATISTICAL COMPARISONS (Wilcoxon signed-rank test)")
    lines.append("-" * 80)
    
    for metric in metrics:
        lines.append(f"\n{metric}:")
        pvalue_df = statistical_comparison_table(df, metric=metric)
        
        # Report significant differences
        significant_pairs = []
        methods_list = pvalue_df.index.tolist()
        
        for i, method_A in enumerate(methods_list):
            for j in range(i + 1, len(methods_list)):
                method_B = methods_list[j]
                pvalue = pvalue_df.loc[method_A, method_B]
                
                if not np.isnan(pvalue) and pvalue < 0.05:
                    # Determine which is better
                    mean_A = df[df['method'] == method_A][metric].mean()
                    mean_B = df[df['method'] == method_B][metric].mean()
                    
                    if metric == 'delta':
                        better = method_A if mean_A < mean_B else method_B
                    else:
                        better = method_A if mean_A > mean_B else method_B
                    
                    significant_pairs.append((method_A, method_B, pvalue, better))
        
        if significant_pairs:
            for method_A, method_B, pvalue, better in significant_pairs:
                lines.append(
                    f"  {method_A} vs {method_B}: p={pvalue:.4f} "
                    f"(*** {better} is significantly better)"
                )
        else:
            lines.append("  No significant differences found (p < 0.05)")
    
    lines.append("")
    lines.append("=" * 80)
    
    return "\n".join(lines)