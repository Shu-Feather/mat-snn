"""
Example: Compare multiple inference methods on benchmark.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from mat_snn.benchmark.comparison import (
    load_multiple_evaluations,
    create_comparison_dataframe,
    generate_comparison_report,
    plot_performance_profile,
    critical_difference_diagram,
)


def main():
    """Compare multiple methods."""
    
    # Configuration
    benchmark_dir = 'benchmark_quick_test'  # Adjust as needed
    
    # Methods to compare (must have corresponding eval_{method}.json files)
    methods_to_compare = [
        'correlation',
        'random',
        'glm',
        # Add more methods here
    ]
    
    print("=" * 80)
    print("METHOD COMPARISON PIPELINE")
    print("=" * 80)
    print(f"\nBenchmark directory: {benchmark_dir}")
    print(f"Methods to compare: {methods_to_compare}")
    print()
    
    # Step 1: Load evaluation results
    print("Step 1: Loading evaluation results...")
    all_results = load_multiple_evaluations(benchmark_dir, methods_to_compare)
    
    if len(all_results) == 0:
        print("ERROR: No evaluation results found!")
        print("Please run evaluations first using:")
        print(f"  python examples/run_benchmark_evaluation.py")
        return
    
    print(f"Loaded results for {len(all_results)} methods")
    
    # Step 2: Create comparison DataFrame
    print("\nStep 2: Creating comparison DataFrame...")
    df = create_comparison_dataframe(all_results)
    print(f"DataFrame shape: {df.shape}")
    print(f"Metrics available: {[col for col in df.columns if col not in ['method', 'r_scale', 'missing_frac']]}")
    
    # Preview
    print("\nPreview:")
    print(df.head(10))
    
    # Step 3: Generate comprehensive comparison report
    print("\nStep 3: Generating comprehensive comparison report...")
    output_dir = f'{benchmark_dir}/comparison_report'
    
    generate_comparison_report(
        all_results,
        output_dir=output_dir,
        metrics=['delta', 'roc_auc', 'sign_accuracy', 'spearman_rho'],
    )
    
    print("\n" + "=" * 80)
    print("COMPARISON COMPLETE!")
    print("=" * 80)
    print(f"\nResults saved to: {output_dir}/")
    print(f"  - comparison_data.csv: Full comparison data")
    print(f"  - pvalues_*.csv: Statistical significance tests")
    print(f"  - rankings_*.csv: Method rankings by condition")
    print(f"  - performance_profile_*.png: Performance profiles")
    print(f"  - critical_difference_*.png: CD diagrams")
    print(f"  - comparison_*.png: Visual comparisons")
    print(f"  - summary_report.txt: Text summary")
    print()


def example_custom_analysis():
    """Example of custom comparison analysis."""
    
    benchmark_dir = 'benchmark_quick_test'
    methods = ['correlation', 'random']
    
    print("\nCustom Analysis Example")
    print("-" * 80)
    
    # Load data
    all_results = load_multiple_evaluations(benchmark_dir, methods)
    df = create_comparison_dataframe(all_results)
    
    # 1. Find best method per condition
    print("\nBest method per condition (by Δ):")
    for (r, m), group in df.groupby(['r_scale', 'missing_frac']):
        best_method = group.loc[group['delta'].idxmin(), 'method']
        best_delta = group['delta'].min()
        print(f"  r={r:.2f}, m={m:.2f}: {best_method} (Δ={best_delta:.4f})")
    
    # 2. Identify worst-case scenarios for each method
    print("\nWorst-case conditions per method:")
    for method in methods:
        method_df = df[df['method'] == method]
        worst_idx = method_df['delta'].idxmax()
        worst_row = method_df.loc[worst_idx]
        
        print(f"\n  {method}:")
        print(f"    Worst condition: r={worst_row['r_scale']:.2f}, m={worst_row['missing_frac']:.2f}")
        print(f"    Δ = {worst_row['delta']:.4f}")
        print(f"    AUC = {worst_row['roc_auc']:.4f}")
    
    # 3. Compute improvement over baseline
    if 'random' in methods and 'correlation' in methods:
        print("\nImprovement over random baseline:")
        
        # Merge dataframes
        df_random = df[df['method'] == 'random'].set_index(['r_scale', 'missing_frac'])
        df_corr = df[df['method'] == 'correlation'].set_index(['r_scale', 'missing_frac'])
        
        improvement = (df_random['delta'] - df_corr['delta']) / df_random['delta'] * 100
        
        print(f"  Mean improvement: {improvement.mean():.1f}%")
        print(f"  Median improvement: {improvement.median():.1f}%")
        print(f"  Max improvement: {improvement.max():.1f}%")
    
    # 4. Performance profile for specific metric
    print("\nGenerating performance profile for Δ...")
    fig = plot_performance_profile(
        df,
        metric='delta',
        save_path=f'{benchmark_dir}/custom_performance_profile.png'
    )
    plt.close(fig)
    print(f"  Saved to: {benchmark_dir}/custom_performance_profile.png")
    
    # 5. Critical difference diagram
    print("\nGenerating critical difference diagram...")
    fig = critical_difference_diagram(
        df,
        metric='delta',
        save_path=f'{benchmark_dir}/custom_cd_diagram.png'
    )
    plt.close(fig)
    print(f"  Saved to: {benchmark_dir}/custom_cd_diagram.png")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Compare inference methods')
    parser.add_argument(
        '--mode',
        type=str,
        default='standard',
        choices=['standard', 'custom'],
        help='Comparison mode',
    )
    
    args = parser.parse_args()
    
    if args.mode == 'standard':
        main()
    elif args.mode == 'custom':
        example_custom_analysis()