"""
Example: Run MAT-SNN benchmark evaluation pipeline.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from mat_snn.benchmark.configs import BenchmarkConfig, get_quick_test_config
from mat_snn.benchmark.runner import BenchmarkRunner
from mat_snn.benchmark.eval_circuit import (
    evaluate_on_benchmark,
    naive_correlation_inference,
    random_inference,
)
from mat_snn.benchmark.visualization import plot_comprehensive_summary


def run_full_benchmark_pipeline():
    """
    Complete benchmark pipeline: simulate → evaluate → visualize.
    """
    print("=" * 80)
    print("MAT-SNN BENCHMARK EVALUATION PIPELINE")
    print("=" * 80)
    print()
    
    # Step 1: Configure benchmark
    print("Step 1: Configuring benchmark...")
    config = get_quick_test_config()  # Use quick config for testing
    
    # Or create custom config:
    # config = BenchmarkConfig(
    #     recurrent_scales=[0.5, 0.75, 1.0, 1.25, 1.5],
    #     missing_fracs=[0.0, 0.3, 0.6, 0.9],
    #     n_repeats=5,
    #     sim_time_ms=5000.0,
    #     discard_time_ms=1000.0,
    #     output_dir='benchmark_custom',
    # )
    
    print(config)
    print()
    
    # Step 2: Run simulations (or skip if already done)
    run_simulations = input("Run simulations? (y/n, default=n): ").lower() == 'y'
    
    if run_simulations:
        print("\nStep 2: Running benchmark simulations...")
        runner = BenchmarkRunner(config)
        results = runner.run(verbose=True)
        print(f"Simulations complete: {len(results)} succeeded")
    else:
        print("\nStep 2: Skipping simulations (using existing data)")
    
    benchmark_dir = config.output_dir
    
    # Step 3: Evaluate inference methods
    print("\nStep 3: Evaluating inference methods...")
    
    # Method 1: Naive correlation
    print("\n  Evaluating: Naive Correlation Inference")
    results_corr = evaluate_on_benchmark(
        benchmark_dir=benchmark_dir,
        inference_fn=naive_correlation_inference,
        n_trials_per_condition=1,  # Single trial for speed
        verbose=True,
        save_results=True,
        output_file=f'{benchmark_dir}/eval_correlation.json',
    )
    
    # Method 2: Random baseline
    print("\n  Evaluating: Random Baseline")
    results_random = evaluate_on_benchmark(
        benchmark_dir=benchmark_dir,
        inference_fn=random_inference,
        n_trials_per_condition=5,  # Multiple trials to get bias-variance
        verbose=True,
        save_results=True,
        output_file=f'{benchmark_dir}/eval_random.json',
    )
    
    # Step 4: Generate visualizations
    print("\nStep 4: Generating visualizations...")
    
    # Correlation method
    print("\n  Generating plots for Correlation method...")
    plot_comprehensive_summary(
        results_corr,
        save_dir=f'{benchmark_dir}/plots_correlation',
        algorithm_name='Naive Correlation',
    )
    
    # Random baseline
    print("\n  Generating plots for Random baseline...")
    plot_comprehensive_summary(
        results_random,
        save_dir=f'{benchmark_dir}/plots_random',
        algorithm_name='Random Baseline',
    )
    
    print("\n" + "=" * 80)
    print("BENCHMARK PIPELINE COMPLETE!")
    print("=" * 80)
    print(f"\nResults saved to: {benchmark_dir}/")
    print(f"  - Simulation data: {benchmark_dir}/rs_*/")
    print(f"  - Evaluation results: {benchmark_dir}/eval_*.json")
    print(f"  - Visualizations: {benchmark_dir}/plots_*/")
    print()
    
    return results_corr, results_random


def example_custom_inference_method():
    """
    Example of implementing and evaluating a custom inference method.
    """
    print("\nExample: Custom GLM-based inference")
    print("-" * 80)
    
    def simple_glm_inference(spikes: np.ndarray, time_window: int = 5, **kwargs) -> np.ndarray:
        """
        Simple GLM-like inference using windowed regression.
        
        For each neuron i, predict its activity from recent activity of other neurons.
        """
        T, N = spikes.shape
        W_inferred = np.zeros((N, N))
        
        for i in range(N):
            # Target: activity of neuron i
            y = spikes[time_window:, i]
            
            # Predictors: recent activity of other neurons
            X_list = []
            for j in range(N):
                if i == j:
                    continue
                # Convolve with rectangular window
                recent = np.convolve(
                    spikes[:, j],
                    np.ones(time_window) / time_window,
                    mode='valid'
                )
                X_list.append(recent)
            
            if len(X_list) == 0:
                continue
            
            X = np.column_stack(X_list)
            
            # Ridge regression
            try:
                from sklearn.linear_model import Ridge
                model = Ridge(alpha=0.1)
                model.fit(X, y)
                
                # Extract coefficients
                coef_idx = 0
                for j in range(N):
                    if i != j:
                        W_inferred[i, j] = model.coef_[coef_idx]
                        coef_idx += 1
            except ImportError:
                print("  Warning: sklearn not available, using least squares")
                # Fallback to OLS
                try:
                    coeffs = np.linalg.lstsq(X, y, rcond=None)[0]
                    coef_idx = 0
                    for j in range(N):
                        if i != j:
                            W_inferred[i, j] = coeffs[coef_idx]
                            coef_idx += 1
                except:
                    pass
        
        return W_inferred
    
    # Evaluate this method
    benchmark_dir = 'benchmark_quick_test'  # Adjust as needed
    
    print(f"Evaluating custom GLM on: {benchmark_dir}")
    
    results_glm = evaluate_on_benchmark(
        benchmark_dir=benchmark_dir,
        inference_fn=simple_glm_inference,
        inference_kwargs={'time_window': 10},
        n_trials_per_condition=3,  # Multiple trials for bias-variance
        verbose=True,
        save_results=True,
        output_file=f'{benchmark_dir}/eval_glm.json',
    )
    
    # Visualize
    plot_comprehensive_summary(
        results_glm,
        save_dir=f'{benchmark_dir}/plots_glm',
        algorithm_name='Simple GLM',
    )
    
    print("\nCustom method evaluation complete!")
    return results_glm


def compare_multiple_methods():
    """
    Compare multiple inference methods on the same benchmark.
    """
    print("\nComparing multiple methods...")
    print("=" * 80)
    
    benchmark_dir = 'benchmark_quick_test'
    
    # Define methods to compare
    methods = {
        'Correlation': (naive_correlation_inference, {}),
        'Random': (random_inference, {}),
        # Add more methods here
    }
    
    all_results = {}
    
    for method_name, (inference_fn, kwargs) in methods.items():
        print(f"\nEvaluating: {method_name}")
        
        results = evaluate_on_benchmark(
            benchmark_dir=benchmark_dir,
            inference_fn=inference_fn,
            inference_kwargs=kwargs,
            n_trials_per_condition=5,
            verbose=True,
            save_results=True,
            output_file=f'{benchmark_dir}/eval_{method_name.lower()}.json',
        )
        
        all_results[method_name] = results
        
        # Generate plots
        plot_comprehensive_summary(
            results,
            save_dir=f'{benchmark_dir}/plots_{method_name.lower()}',
            algorithm_name=method_name,
        )
    
    # Create comparison plots
    print("\nGenerating comparison plots...")
    create_comparison_plots(all_results, save_dir=f'{benchmark_dir}/plots_comparison')
    
    print("\nComparison complete!")
    return all_results


def create_comparison_plots(all_results: dict, save_dir: str):
    """
    Create side-by-side comparison plots for multiple methods.
    """
    import matplotlib.pyplot as plt
    from mat_snn.benchmark.eval_circuit import create_metrics_heatmap_data
    
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    n_methods = len(all_results)
    metrics_to_compare = ['delta', 'roc_auc', 'sign_accuracy']
    
    for metric in metrics_to_compare:
        fig, axes = plt.subplots(1, n_methods, figsize=(6 * n_methods, 5))
        
        if n_methods == 1:
            axes = [axes]
        
        for idx, (method_name, results) in enumerate(all_results.items()):
            r_vals, m_vals, grid = create_metrics_heatmap_data(results, metric)
            
            ax = axes[idx]
            im = ax.imshow(
                grid,
                aspect='auto',
                origin='lower',
                cmap='RdYlGn' if metric != 'delta' else 'Reds',
                extent=[m_vals.min(), m_vals.max(), r_vals.min(), r_vals.max()],
            )
            
            ax.set_xlabel('Missing Fraction (m)')
            if idx == 0:
                ax.set_ylabel('Recurrent Strength (r)')
            ax.set_title(f'{method_name}')
            
            plt.colorbar(im, ax=ax)
        
        plt.suptitle(f'{metric.upper()} Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        fig.savefig(save_dir / f'{metric}_comparison.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
        
        print(f"  Saved {metric}_comparison.png")


def analyze_bias_variance_tradeoff():
    """
    Detailed analysis of bias-variance tradeoff across (r, m) space.
    """
    import matplotlib.pyplot as plt
    from mat_snn.benchmark.eval_circuit import create_metrics_heatmap_data
    
    print("\nBias-Variance Tradeoff Analysis")
    print("=" * 80)
    
    benchmark_dir = 'benchmark_quick_test'
    
    # Need results with multiple trials
    results_file = f'{benchmark_dir}/eval_correlation.json'
    
    import json
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    # Check if bias-variance data available
    individual = results.get('individual_results', [])
    if len(individual) == 0 or not individual[0].get('has_bias_variance', False):
        print("No bias-variance data available. Run evaluation with n_trials > 1.")
        return
    
    # Extract data
    r_vals, m_vals, delta_b_grid = create_metrics_heatmap_data(results, 'delta_b')
    _, _, delta_v_grid = create_metrics_heatmap_data(results, 'delta_v')
    _, _, theta_b_grid = create_metrics_heatmap_data(results, 'theta_b')
    
    # Create analysis plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. Bias error heatmap
    im1 = axes[0, 0].imshow(
        delta_b_grid, aspect='auto', origin='lower', cmap='Reds',
        extent=[m_vals.min(), m_vals.max(), r_vals.min(), r_vals.max()],
    )
    axes[0, 0].set_xlabel('Missing Fraction (m)')
    axes[0, 0].set_ylabel('Recurrent Strength (r)')
    axes[0, 0].set_title('(A) Bias Error Δ_b(r, m)')
    plt.colorbar(im1, ax=axes[0, 0])
    
    # 2. Variance error heatmap
    im2 = axes[0, 1].imshow(
        delta_v_grid, aspect='auto', origin='lower', cmap='Blues',
        extent=[m_vals.min(), m_vals.max(), r_vals.min(), r_vals.max()],
    )
    axes[0, 1].set_xlabel('Missing Fraction (m)')
    axes[0, 1].set_ylabel('Recurrent Strength (r)')
    axes[0, 1].set_title('(B) Variance Error Δ_v(r, m)')
    plt.colorbar(im2, ax=axes[0, 1])
    
    # 3. Bias angle heatmap
    im3 = axes[1, 0].imshow(
        theta_b_grid, aspect='auto', origin='lower', cmap='RdYlGn_r',
        extent=[m_vals.min(), m_vals.max(), r_vals.min(), r_vals.max()],
        vmin=0, vmax=1,
    )
    axes[1, 0].set_xlabel('Missing Fraction (m)')
    axes[1, 0].set_ylabel('Recurrent Strength (r)')
    axes[1, 0].set_title('(C) Bias Angle θ_b(r, m)')
    cbar3 = plt.colorbar(im3, ax=axes[1, 0])
    cbar3.set_label('0=variance dominant, 1=bias dominant')
    
    # 4. Bias vs variance scatter (per condition)
    delta_b_flat = delta_b_grid.flatten()
    delta_v_flat = delta_v_grid.flatten()
    theta_b_flat = theta_b_grid.flatten()
    
    # Remove NaNs
    valid = ~(np.isnan(delta_b_flat) | np.isnan(delta_v_flat))
    delta_b_valid = delta_b_flat[valid]
    delta_v_valid = delta_v_flat[valid]
    theta_b_valid = theta_b_flat[valid]
    
    scatter = axes[1, 1].scatter(
        delta_v_valid, delta_b_valid,
        c=theta_b_valid, cmap='RdYlGn_r',
        s=100, alpha=0.7, edgecolors='black', linewidths=0.5,
        vmin=0, vmax=1,
    )
    axes[1, 1].plot([0, max(delta_v_valid)], [0, max(delta_v_valid)],
                     'k--', alpha=0.3, label='Δ_b = Δ_v')
    axes[1, 1].set_xlabel('Variance Error (Δ_v)')
    axes[1, 1].set_ylabel('Bias Error (Δ_b)')
    axes[1, 1].set_title('(D) Bias vs Variance (per condition)')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    plt.colorbar(scatter, ax=axes[1, 1], label='θ_b')
    
    plt.tight_layout()
    
    save_path = f'{benchmark_dir}/bias_variance_analysis.png'
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"Saved bias-variance analysis to: {save_path}")
    
    # Print summary statistics
    print("\nBias-Variance Summary Statistics:")
    print("-" * 80)
    print(f"Mean Δ_b: {np.nanmean(delta_b_valid):.4f} ± {np.nanstd(delta_b_valid):.4f}")
    print(f"Mean Δ_v: {np.nanmean(delta_v_valid):.4f} ± {np.nanstd(delta_v_valid):.4f}")
    print(f"Mean θ_b: {np.nanmean(theta_b_valid):.4f} ± {np.nanstd(theta_b_valid):.4f}")
    print()
    print(f"Conditions with bias-dominant error (θ_b > 0.7): {(theta_b_valid > 0.7).sum()}")
    print(f"Conditions with variance-dominant error (θ_b < 0.3): {(theta_b_valid < 0.3).sum()}")
    print("-" * 80)


def export_results_to_dataframe():
    """
    Export evaluation results to pandas DataFrame for further analysis.
    """
    import pandas as pd
    import json
    
    print("\nExporting results to DataFrame...")
    
    benchmark_dir = 'benchmark_quick_test'
    results_file = f'{benchmark_dir}/eval_correlation.json'
    
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    # Convert individual results to DataFrame
    df = pd.DataFrame(results['individual_results'])
    
    # Save to CSV
    csv_path = f'{benchmark_dir}/results_table.csv'
    df.to_csv(csv_path, index=False)
    
    print(f"Saved results table to: {csv_path}")
    print(f"Shape: {df.shape}")
    print("\nColumns:", list(df.columns))
    print("\nPreview:")
    print(df.head())
    
    return df


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run MAT-SNN benchmark evaluation')
    parser.add_argument(
        '--mode',
        type=str,
        default='full',
        choices=['full', 'custom', 'compare', 'bias_variance', 'export'],
        help='Execution mode',
    )
    
    args = parser.parse_args()
    
    if args.mode == 'full':
        # Full pipeline: simulate, evaluate, visualize
        results_corr, results_random = run_full_benchmark_pipeline()
    
    elif args.mode == 'custom':
        # Example custom method
        results_glm = example_custom_inference_method()
    
    elif args.mode == 'compare':
        # Compare multiple methods
        all_results = compare_multiple_methods()
    
    elif args.mode == 'bias_variance':
        # Detailed bias-variance analysis
        analyze_bias_variance_tradeoff()
    
    elif args.mode == 'export':
        # Export to DataFrame
        df = export_results_to_dataframe()
    
    print("\nDone!")