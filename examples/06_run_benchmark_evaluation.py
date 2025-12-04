"""
Example: Run MAT-SNN benchmark evaluation pipeline.

Usage:
    # Full pipeline (simulate + evaluate + visualize)
    python examples/06_run_benchmark_evaluation.py --mode full
    
    # Evaluate only (skip simulation)
    python examples/06_run_benchmark_evaluation.py --mode eval_only
    
    # Custom method
    python examples/06_run_benchmark_evaluation.py --mode custom
    
    # Compare multiple methods
    python examples/06_run_benchmark_evaluation.py --mode compare
    
    # Export to DataFrame
    python examples/06_run_benchmark_evaluation.py --mode export
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from mat_snn.benchmark import (
    BenchmarkConfig,
    BenchmarkRunner,
    CircuitInferenceEvaluator,
    evaluate_on_benchmark,
    naive_correlation_inference,
    random_inference,
    plot_comprehensive_summary,
    get_quick_test_config,
)


def run_full_pipeline():
    """
    Complete pipeline: simulate → evaluate → visualize.
    """
    print("=" * 80)
    print("MAT-SNN BENCHMARK EVALUATION PIPELINE")
    print("=" * 80)
    print()
    
    # Step 1: Configure benchmark
    print("Step 1: Configuring benchmark...")
    
    # Use quick test config (small for testing)
    config = get_quick_test_config()
    
    # Or create custom config:
    # config = BenchmarkConfig(
    #     recurrent_scales=[0.8, 1.0, 1.2],
    #     missing_fracs=[0.0, 0.3, 0.6],
    #     n_repeats=3,
    #     sim_time_ms=5000.0,
    #     discard_time_ms=1000.0,
    #     output_dir='my_benchmark',
    # )
    
    print(config)
    print()
    
    # Step 2: Run simulations
    print("\nStep 2: Running simulations...")
    response = input("Run simulations? This may take a while. (y/n, default=y): ").lower()
    
    if response != 'n':
        runner = BenchmarkRunner(config)
        results = runner.run(verbose=True)
        print(f"\n✓ Simulations complete: {len(results)} succeeded")
    else:
        print("Skipping simulations (using existing data if available)")
    
    benchmark_dir = config.output_dir
    
    # Step 3: Evaluate inference methods
    print("\nStep 3: Evaluating inference methods...")
    
    # Method 1: Naive Correlation
    print("\n  → Evaluating: Naive Correlation")
    results_corr = evaluate_on_benchmark(
        benchmark_dir=benchmark_dir,
        inference_fn=naive_correlation_inference,
        n_trials_per_condition=1,
        verbose=True,
        save_results=True,
        output_file=f'{benchmark_dir}/eval_correlation.json',
    )
    
    # Method 2: Random Baseline
    print("\n  → Evaluating: Random Baseline")
    results_random = evaluate_on_benchmark(
        benchmark_dir=benchmark_dir,
        inference_fn=random_inference,
        n_trials_per_condition=5,  # Multiple trials for bias-variance
        verbose=True,
        save_results=True,
        output_file=f'{benchmark_dir}/eval_random.json',
    )
    
    # Step 4: Generate visualizations
    print("\nStep 4: Generating visualizations...")
    
    print("\n  → Plotting Correlation method...")
    plot_comprehensive_summary(
        results_corr,
        save_dir=f'{benchmark_dir}/plots_correlation',
        algorithm_name='Naive Correlation',
    )
    
    print("\n  → Plotting Random baseline...")
    plot_comprehensive_summary(
        results_random,
        save_dir=f'{benchmark_dir}/plots_random',
        algorithm_name='Random Baseline',
    )
    
    # Summary
    print("\n" + "=" * 80)
    print("BENCHMARK PIPELINE COMPLETE!")
    print("=" * 80)
    print(f"\nResults saved to: {benchmark_dir}/")
    print(f"  📁 Simulation data: {benchmark_dir}/rs_*/")
    print(f"  📊 Evaluation results: {benchmark_dir}/eval_*.json")
    print(f"  📈 Visualizations: {benchmark_dir}/plots_*/")
    print()
    
    return results_corr, results_random


def run_eval_only():
    """
    Evaluate on existing benchmark (skip simulation).
    """
    print("=" * 80)
    print("EVALUATION ONLY MODE")
    print("=" * 80)
    print()
    
    # Specify benchmark directory
    benchmark_dir = input("Enter benchmark directory (default='benchmark_quick_test'): ").strip()
    if not benchmark_dir:
        benchmark_dir = 'benchmark_quick_test'
    
    if not Path(benchmark_dir).exists():
        print(f"ERROR: Directory {benchmark_dir} not found!")
        print("Please run simulations first or specify correct directory.")
        return
    
    print(f"Using benchmark directory: {benchmark_dir}")
    
    # Evaluate correlation method
    print("\nEvaluating Naive Correlation...")
    results = evaluate_on_benchmark(
        benchmark_dir=benchmark_dir,
        inference_fn=naive_correlation_inference,
        n_trials_per_condition=1,
        verbose=True,
        save_results=True,
        output_file=f'{benchmark_dir}/eval_correlation.json',
    )
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    plot_comprehensive_summary(
        results,
        save_dir=f'{benchmark_dir}/plots_correlation',
        algorithm_name='Naive Correlation',
    )
    
    print(f"\n✓ Complete! Results in: {benchmark_dir}/")
    
    return results


def run_custom_method():
    """
    Example: Evaluate a custom inference method.
    """
    print("=" * 80)
    print("CUSTOM METHOD EVALUATION")
    print("=" * 80)
    print()
    
    # Define custom inference method
    def my_glm_inference(spikes: np.ndarray, time_window: int = 10, **kwargs) -> np.ndarray:
        """
        Simple GLM-like inference.
        """
        T, N = spikes.shape
        W_inferred = np.zeros((N, N))
        
        for i in range(N):
            # Target: spike train of neuron i
            y = spikes[time_window:, i]
            
            # Predictors: recent activity of other neurons
            X_list = []
            for j in range(N):
                if i == j:
                    continue
                # Windowed spike count
                windowed = np.convolve(
                    spikes[:, j],
                    np.ones(time_window) / time_window,
                    mode='valid'
                )
                X_list.append(windowed)
            
            if len(X_list) == 0:
                continue
            
            X = np.column_stack(X_list)
            
            # Ridge regression
            try:
                from sklearn.linear_model import Ridge
                model = Ridge(alpha=0.1)
                model.fit(X, y)
                
                coef_idx = 0
                for j in range(N):
                    if i != j:
                        W_inferred[i, j] = model.coef_[coef_idx]
                        coef_idx += 1
            except ImportError:
                print("  Warning: sklearn not available")
                pass
        
        return W_inferred
    
    # Benchmark directory
    benchmark_dir = 'benchmark_quick_test'
    
    if not Path(benchmark_dir).exists():
        print(f"ERROR: {benchmark_dir} not found. Run simulations first.")
        return
    
    # Evaluate
    print(f"Evaluating custom GLM method on: {benchmark_dir}")
    results = evaluate_on_benchmark(
        benchmark_dir=benchmark_dir,
        inference_fn=my_glm_inference,
        inference_kwargs={'time_window': 10},
        n_trials_per_condition=3,
        verbose=True,
        save_results=True,
        output_file=f'{benchmark_dir}/eval_glm.json',
    )
    
    # Visualize
    print("\nGenerating visualizations...")
    plot_comprehensive_summary(
        results,
        save_dir=f'{benchmark_dir}/plots_glm',
        algorithm_name='Simple GLM',
    )
    
    print(f"\n✓ Complete! Results in: {benchmark_dir}/plots_glm/")
    
    return results


def run_comparison():
    """
    Compare multiple methods.
    """
    print("=" * 80)
    print("METHOD COMPARISON")
    print("=" * 80)
    print()
    
    from mat_snn.benchmark.comparison import generate_comparison_report
    
    benchmark_dir = 'benchmark_quick_test'
    
    if not Path(benchmark_dir).exists():
        print(f"ERROR: {benchmark_dir} not found.")
        return
    
    # Check which evaluation files exist
    eval_files = list(Path(benchmark_dir).glob('eval_*.json'))
    
    if len(eval_files) == 0:
        print("No evaluation files found. Please run evaluations first.")
        return
    
    print(f"Found {len(eval_files)} evaluation files:")
    for f in eval_files:
        print(f"  - {f.name}")
    
    # Load all results
    import json
    all_results = {}
    
    for eval_file in eval_files:
        method_name = eval_file.stem.replace('eval_', '')
        with open(eval_file, 'r') as f:
            all_results[method_name] = json.load(f)
    
    # Generate comparison report
    print("\nGenerating comparison report...")
    output_dir = f'{benchmark_dir}/comparison_report'
    
    generate_comparison_report(
        all_results,
        output_dir=output_dir,
        metrics=['delta', 'roc_auc', 'sign_accuracy'],
    )
    
    print(f"\n✓ Complete! Comparison report in: {output_dir}/")


def export_to_dataframe():
    """
    Export results to pandas DataFrame.
    """
    print("=" * 80)
    print("EXPORT TO DATAFRAME")
    print("=" * 80)
    print()
    
    import pandas as pd
    import json
    
    benchmark_dir = 'benchmark_quick_test'
    eval_file = f'{benchmark_dir}/eval_correlation.json'
    
    if not Path(eval_file).exists():
        print(f"ERROR: {eval_file} not found.")
        return
    
    # Load results
    with open(eval_file, 'r') as f:
        results = json.load(f)
    
    # Convert to DataFrame
    df = pd.DataFrame(results['individual_results'])
    
    # Save to CSV
    csv_path = f'{benchmark_dir}/results_table.csv'
    df.to_csv(csv_path, index=False)
    
    print(f"✓ Saved to: {csv_path}")
    print(f"Shape: {df.shape}")
    print("\nColumns:", list(df.columns))
    print("\nPreview:")
    print(df.head(10))
    
    return df


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Run MAT-SNN benchmark evaluation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Full pipeline
    python examples/06_run_benchmark_evaluation.py --mode full
    
    # Evaluate only (skip simulation)
    python examples/06_run_benchmark_evaluation.py --mode eval_only
    
    # Custom method
    python examples/06_run_benchmark_evaluation.py --mode custom
    
    # Compare methods
    python examples/06_run_benchmark_evaluation.py --mode compare
        """
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        default='full',
        choices=['full', 'eval_only', 'custom', 'compare', 'export'],
        help='Execution mode (default: full)',
    )
    
    args = parser.parse_args()
    
    try:
        if args.mode == 'full':
            results = run_full_pipeline()
        
        elif args.mode == 'eval_only':
            results = run_eval_only()
        
        elif args.mode == 'custom':
            results = run_custom_method()
        
        elif args.mode == 'compare':
            run_comparison()
        
        elif args.mode == 'export':
            df = export_to_dataframe()
        
        print("\n✅ Done!")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
        sys.exit(1)
    
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)