"""
Example 5: Run benchmark and evaluate inference method.
Demonstrates the complete benchmark → inference → evaluation pipeline.
"""

import numpy as np
from pathlib import Path

from mat_snn.benchmark import (
    BenchmarkConfig,
    BenchmarkRunner,
    CircuitInferenceEvaluator,
    evaluate_on_benchmark,
    naive_correlation_inference,
)


def my_inference_method(spikes: np.ndarray, **kwargs) -> np.ndarray:
    """
    Custom inference method (placeholder for your algorithm).
    
    Args:
        spikes: [T, N] spike train
    
    Returns:
        W_inferred: [N, N] connectivity estimate
    """
    # Example: Simple correlation-based inference
    N = spikes.shape[1]
    
    # Compute pairwise correlation
    W = np.corrcoef(spikes.T)
    
    # Remove self-connections
    np.fill_diagonal(W, 0)
    
    # Threshold small values
    threshold = 0.1
    W[np.abs(W) < threshold] = 0
    
    return W


def main():
    print("="*70)
    print("BENCHMARK WITH CIRCUIT INFERENCE EVALUATION")
    print("="*70)
    
    # ========== STEP 1: Configure and Run Benchmark ==========
    print("\n[Step 1] Configuring benchmark...")
    
    # Use quick test config for demonstration
    config = BenchmarkConfig(
        recurrent_scales=[0.8, 1.0, 1.2],
        missing_fracs=[0.0, 0.3, 0.6],
        n_repeats=3,
        sim_time_ms=5000.0,
        discard_time_ms=1000.0,
        N_e=100,
        N_i=25,
        output_dir='benchmark_inference_demo',
        device='cuda',
    )
    
    print(f"Total simulations: {config.total_simulations}")
    
    # Check if benchmark already exists
    output_dir = Path(config.output_dir)
    if (output_dir / 'summary.json').exists():
        print(f"\nBenchmark already exists at {output_dir}")
        print("Skipping simulation, loading existing results...")
        run_simulation = False
    else:
        print("\nRunning benchmark simulations...")
        run_simulation = True
    
    if run_simulation:
        runner = BenchmarkRunner(config)
        results = runner.run(verbose=True)
        print(f"\nCompleted {len(results)} simulations")
    
    # ========== STEP 2: Evaluate Single Simulation ==========
    print("\n[Step 2] Evaluating inference on a single simulation...")
    
    # Pick first simulation
    from mat_snn.benchmark import load_benchmark_results
    summary = load_benchmark_results(config.output_dir)
    first_sim = summary['results'][0]
    sim_dir = output_dir / first_sim['dir_name']
    
    print(f"Evaluating: {first_sim['dir_name']}")
    print(f"  Recurrent scale: {first_sim['recurrent_scale']}")
    print(f"  Missing fraction: {first_sim['missing_frac']}")
    print(f"  Observed neurons: {first_sim['N_observed']}")
    
    # Create evaluator
    evaluator = CircuitInferenceEvaluator(str(sim_dir))
    
    # Evaluate custom method
    metrics = evaluator.evaluate_method(my_inference_method)
    
    print("\nMetrics:")
    for key, value in metrics.items():
        if not np.isnan(value):
            print(f"  {key}: {value:.4f}")
    
    # ========== STEP 3: Evaluate Across All Simulations ==========
    print("\n[Step 3] Evaluating across all simulations...")
    
    # Evaluate on full benchmark
    full_results = evaluate_on_benchmark(
        benchmark_dir=config.output_dir,
        inference_fn=my_inference_method,
        verbose=True,
    )
    
    # Print aggregated results
    print("\nAggregated Results:")
    agg = full_results['aggregated']
    
    key_metrics = ['auroc', 'average_precision', 'sign_accuracy', 'f1_score']
    for metric in key_metrics:
        mean_key = f'{metric}_mean'
        std_key = f'{metric}_std'
        if mean_key in agg:
            print(f"  {metric}: {agg[mean_key]:.4f} ± {agg[std_key]:.4f}")
    
    # ========== STEP 4: Analyze by Condition ==========
    print("\n[Step 4] Analyzing by recurrent strength and missing fraction...")
    
    # Group by conditions
    from collections import defaultdict
    grouped = defaultdict(list)
    
    for result in full_results['individual_results']:
        key = (result['recurrent_scale'], result['missing_frac'])
        grouped[key].append(result)
    
    # Print summary table
    print("\n" + "="*80)
    print(f"{'R_scale':<10} {'Missing':<10} {'N':<5} {'AUROC':<10} {'AP':<10} {'F1':<10}")
    print("="*80)
    
    for (r_scale, miss_frac), results in sorted(grouped.items()):
        aurocs = [r['auroc'] for r in results if not np.isnan(r.get('auroc', np.nan))]
        aps = [r['average_precision'] for r in results if not np.isnan(r.get('average_precision', np.nan))]
        f1s = [r['f1_score'] for r in results if not np.isnan(r.get('f1_score', np.nan))]
        
        if len(aurocs) > 0:
            print(f"{r_scale:<10.2f} {miss_frac:<10.2f} {len(results):<5} "
                  f"{np.mean(aurocs):<10.4f} {np.mean(aps):<10.4f} {np.mean(f1s):<10.4f}")
    
    print("="*80)
    
    # ========== STEP 5: Compare Multiple Methods ==========
    print("\n[Step 5] Comparing multiple inference methods...")
    
    methods = {
        'Custom': my_inference_method,
        'Correlation': naive_correlation_inference,
    }
    
    comparison = {}
    
    for name, method in methods.items():
        print(f"\nEvaluating {name}...")
        results = evaluate_on_benchmark(
            benchmark_dir=config.output_dir,
            inference_fn=method,
            verbose=False,
        )
        comparison[name] = results['aggregated']
    
    # Print comparison
    print("\n" + "="*60)
    print(f"{'Method':<15} {'AUROC':<15} {'AP':<15} {'F1':<15}")
    print("="*60)
    
    for name, agg in comparison.items():
        auroc = agg.get('auroc_mean', np.nan)
        ap = agg.get('average_precision_mean', np.nan)
        f1 = agg.get('f1_score_mean', np.nan)
        print(f"{name:<15} {auroc:<15.4f} {ap:<15.4f} {f1:<15.4f}")
    
    print("="*60)
    
    # ========== STEP 6: Visualize Results ==========
    print("\n[Step 6] Creating visualizations...")
    
    try:
        import matplotlib.pyplot as plt
        
        # Extract data for plotting
        r_scales = sorted(set(r['recurrent_scale'] for r in full_results['individual_results']))
        miss_fracs = sorted(set(r['missing_frac'] for r in full_results['individual_results']))
        
        # Create heatmap of AUROC
        auroc_grid = np.zeros((len(r_scales), len(miss_fracs)))
        
        for i, r_scale in enumerate(r_scales):
            for j, miss_frac in enumerate(miss_fracs):
                matches = [
                    r for r in full_results['individual_results']
                    if r['recurrent_scale'] == r_scale and r['missing_frac'] == miss_frac
                ]
                if matches:
                    aurocs = [r['auroc'] for r in matches if not np.isnan(r.get('auroc', np.nan))]
                    auroc_grid[i, j] = np.mean(aurocs) if aurocs else np.nan
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(auroc_grid, aspect='auto', cmap='viridis', origin='lower')
        
        ax.set_xticks(range(len(miss_fracs)))
        ax.set_xticklabels([f'{f:.1f}' for f in miss_fracs])
        ax.set_yticks(range(len(r_scales)))
        ax.set_yticklabels([f'{s:.1f}' for s in r_scales])
        
        ax.set_xlabel('Missing Fraction', fontsize=12)
        ax.set_ylabel('Recurrent Scale', fontsize=12)
        ax.set_title('Circuit Inference AUROC', fontsize=14)
        
        plt.colorbar(im, ax=ax, label='AUROC')
        
        # Add values to cells
        for i in range(len(r_scales)):
            for j in range(len(miss_fracs)):
                value = auroc_grid[i, j]
                if not np.isnan(value):
                    text = ax.text(j, i, f'{value:.2f}',
                                 ha="center", va="center", color="white", fontsize=9)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'inference_auroc_heatmap.png', dpi=150)
        print(f"Saved heatmap to {output_dir / 'inference_auroc_heatmap.png'}")
        plt.show()
        
    except ImportError:
        print("Matplotlib not available, skipping visualization")
    
    print("\n" + "="*70)
    print("BENCHMARK EVALUATION COMPLETE!")
    print("="*70)


if __name__ == '__main__':
    main()