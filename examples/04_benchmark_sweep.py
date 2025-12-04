"""
Example 4: Benchmark parameter sweep
Systematic exploration of recurrent strength × missing neuron fraction.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

from mat_snn.benchmark import (
    BenchmarkConfig,
    BenchmarkRunner,
    load_benchmark_results,
)


def plot_benchmark_heatmaps(summary_file: str, output_dir: str):
    """
    Create comprehensive visualization of benchmark results.
    
    Args:
        summary_file: Path to summary.json
        output_dir: Directory to save plots
    """
    # Load results
    with open(summary_file, 'r') as f:
        summary = json.load(f)
    
    results = summary['results']
    config = summary['config']
    
    recurrent_scales = sorted(set(r['recurrent_scale'] for r in results))
    missing_fracs = sorted(set(r['missing_frac'] for r in results))
    
    n_r = len(recurrent_scales)
    n_m = len(missing_fracs)
    
    # Initialize grids for different metrics
    metrics_to_plot = [
        ('mean_rate_exc', 'Mean Excitatory Firing Rate (Hz)', 'viridis'),
        ('mean_rate_inh', 'Mean Inhibitory Firing Rate (Hz)', 'viridis'),
        ('mean_lv_exc', 'Mean Excitatory Lv', 'plasma'),
        ('mean_lv_inh', 'Mean Inhibitory Lv', 'plasma'),
    ]
    
    grids = {metric: np.zeros((n_r, n_m)) for metric, _, _ in metrics_to_plot}
    counts = np.zeros((n_r, n_m))
    
    # Fill grids
    for result in results:
        r_idx = recurrent_scales.index(result['recurrent_scale'])
        m_idx = missing_fracs.index(result['missing_frac'])
        
        for metric, _, _ in metrics_to_plot:
            if metric in result and result[metric] is not None:
                grids[metric][r_idx, m_idx] += result[metric]
        
        counts[r_idx, m_idx] += 1
    
    # Average over repeats
    for metric in grids:
        grids[metric] = np.divide(grids[metric], counts, 
                                  where=counts>0, 
                                  out=np.full_like(grids[metric], np.nan))
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    for idx, (metric, title, cmap) in enumerate(metrics_to_plot):
        ax = axes[idx]
        
        # Plot heatmap
        im = ax.imshow(grids[metric], aspect='auto', origin='lower', cmap=cmap)
        
        # Set ticks
        ax.set_xticks(range(n_m))
        ax.set_xticklabels([f'{f:.2f}' for f in missing_fracs])
        ax.set_yticks(range(n_r))
        ax.set_yticklabels([f'{s:.2f}' for s in recurrent_scales])
        
        ax.set_xlabel('Missing Fraction', fontsize=11)
        ax.set_ylabel('Recurrent Scale', fontsize=11)
        ax.set_title(title, fontsize=12)
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax)
        
        # Add text annotations
        for i in range(n_r):
            for j in range(n_m):
                value = grids[metric][i, j]
                if not np.isnan(value):
                    text_color = 'white' if value > grids[metric][~np.isnan(grids[metric])].mean() else 'black'
                    ax.text(j, i, f'{value:.1f}',
                           ha="center", va="center", 
                           color=text_color, fontsize=8)
    
    plt.suptitle(f'Benchmark Results: Recurrent Strength × Missing Neurons\n'
                 f'(N_e={config["N_e"]}, N_i={config["N_i"]}, '
                 f'{config["n_repeats"]} repeats per condition)',
                 fontsize=13, y=0.995)
    
    plt.tight_layout()
    
    output_path = Path(output_dir) / 'benchmark_heatmaps.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  Saved heatmaps to {output_path}")
    plt.show()


def plot_firing_rate_trends(summary_file: str, output_dir: str):
    """
    Plot firing rate trends across conditions.
    """
    with open(summary_file, 'r') as f:
        summary = json.load(f)
    
    results = summary['results']
    
    recurrent_scales = sorted(set(r['recurrent_scale'] for r in results))
    missing_fracs = sorted(set(r['missing_frac'] for r in results))
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Firing rate vs recurrent scale (for different missing fractions)
    ax = axes[0]
    for miss_frac in missing_fracs:
        rates_e = []
        rates_i = []
        
        for r_scale in recurrent_scales:
            matching = [r for r in results 
                       if abs(r['recurrent_scale'] - r_scale) < 0.01 
                       and abs(r['missing_frac'] - miss_frac) < 0.01]
            
            if matching:
                rates_e.append(np.mean([r['mean_rate_exc'] for r in matching]))
                rates_i.append(np.mean([r['mean_rate_inh'] for r in matching]))
        
        ax.plot(recurrent_scales, rates_e, 'o-', label=f'E (miss={miss_frac:.1f})', linewidth=2)
        ax.plot(recurrent_scales, rates_i, 's--', label=f'I (miss={miss_frac:.1f})', linewidth=2, alpha=0.7)
    
    ax.set_xlabel('Recurrent Scale', fontsize=12)
    ax.set_ylabel('Mean Firing Rate (Hz)', fontsize=12)
    ax.set_title('Firing Rate vs Recurrent Strength', fontsize=13)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    
    # Plot 2: Lv vs missing fraction (for different recurrent scales)
    ax = axes[1]
    for r_scale in recurrent_scales:
        lv_e = []
        lv_i = []
        
        for miss_frac in missing_fracs:
            matching = [r for r in results 
                       if abs(r['recurrent_scale'] - r_scale) < 0.01 
                       and abs(r['missing_frac'] - miss_frac) < 0.01]
            
            if matching:
                lv_e.append(np.nanmean([r['mean_lv_exc'] for r in matching]))
                lv_i.append(np.nanmean([r['mean_lv_inh'] for r in matching]))
        
        ax.plot(missing_fracs, lv_e, 'o-', label=f'E (r={r_scale:.1f})', linewidth=2)
        ax.plot(missing_fracs, lv_i, 's--', label=f'I (r={r_scale:.1f})', linewidth=2, alpha=0.7)
    
    ax.set_xlabel('Missing Fraction', fontsize=12)
    ax.set_ylabel('Mean Lv', fontsize=12)
    ax.set_title('Irregularity vs Missing Neurons', fontsize=13)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    output_path = Path(output_dir) / 'benchmark_trends.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  Saved trend plots to {output_path}")
    plt.show()


def print_summary_statistics(summary_file: str):
    """
    Print detailed summary statistics.
    """
    with open(summary_file, 'r') as f:
        summary = json.load(f)
    
    results = summary['results']
    config = summary['config']
    
    print("\n" + "="*70)
    print("BENCHMARK SUMMARY STATISTICS")
    print("="*70)
    
    print(f"\nConfiguration:")
    print(f"  Network size: {config['N_e']} E + {config['N_i']} I = {config['N_e']+config['N_i']} neurons")
    print(f"  Simulation time: {config['sim_time_ms']} ms (discard {config['discard_time_ms']} ms)")
    print(f"  Total simulations: {len(results)}")
    
    # Overall statistics
    all_rates_e = [r['mean_rate_exc'] for r in results]
    all_rates_i = [r['mean_rate_inh'] for r in results]
    all_lv_e = [r['mean_lv_exc'] for r in results if not np.isnan(r['mean_lv_exc'])]
    all_lv_i = [r['mean_lv_inh'] for r in results if not np.isnan(r['mean_lv_inh'])]
    
    print(f"\nOverall Statistics:")
    print(f"  Excitatory firing rate: {np.mean(all_rates_e):.2f} ± {np.std(all_rates_e):.2f} Hz")
    print(f"  Inhibitory firing rate: {np.mean(all_rates_i):.2f} ± {np.std(all_rates_i):.2f} Hz")
    print(f"  Excitatory Lv: {np.mean(all_lv_e):.3f} ± {np.std(all_lv_e):.3f}")
    print(f"  Inhibitory Lv: {np.mean(all_lv_i):.3f} ± {np.std(all_lv_i):.3f}")
    
    # Statistics by condition
    print(f"\nStatistics by Recurrent Scale:")
    print(f"  {'Scale':<8} {'N':<5} {'Rate_E':<12} {'Rate_I':<12} {'Lv_E':<12} {'Lv_I':<12}")
    print(f"  {'-'*60}")
    
    recurrent_scales = sorted(set(r['recurrent_scale'] for r in results))
    for r_scale in recurrent_scales:
        matching = [r for r in results if abs(r['recurrent_scale'] - r_scale) < 0.01]
        
        rates_e = [r['mean_rate_exc'] for r in matching]
        rates_i = [r['mean_rate_inh'] for r in matching]
        lv_e = [r['mean_lv_exc'] for r in matching if not np.isnan(r['mean_lv_exc'])]
        lv_i = [r['mean_lv_inh'] for r in matching if not np.isnan(r['mean_lv_inh'])]
        
        print(f"  {r_scale:<8.2f} {len(matching):<5} "
              f"{np.mean(rates_e):<12.2f} {np.mean(rates_i):<12.2f} "
              f"{np.mean(lv_e):<12.3f} {np.mean(lv_i):<12.3f}")
    
    print(f"\nStatistics by Missing Fraction:")
    print(f"  {'Missing':<8} {'N':<5} {'Rate_E':<12} {'Rate_I':<12} {'Lv_E':<12} {'Lv_I':<12}")
    print(f"  {'-'*60}")
    
    missing_fracs = sorted(set(r['missing_frac'] for r in results))
    for miss_frac in missing_fracs:
        matching = [r for r in results if abs(r['missing_frac'] - miss_frac) < 0.01]
        
        rates_e = [r['mean_rate_exc'] for r in matching]
        rates_i = [r['mean_rate_inh'] for r in matching]
        lv_e = [r['mean_lv_exc'] for r in matching if not np.isnan(r['mean_lv_exc'])]
        lv_i = [r['mean_lv_inh'] for r in matching if not np.isnan(r['mean_lv_inh'])]
        
        print(f"  {miss_frac:<8.2f} {len(matching):<5} "
              f"{np.mean(rates_e):<12.2f} {np.mean(rates_i):<12.2f} "
              f"{np.mean(lv_e):<12.3f} {np.mean(lv_i):<12.3f}")
    
    print("="*70)


def main():
    print("="*70)
    print("MAT-SNN BENCHMARK PARAMETER SWEEP")
    print("="*70)
    
    # ========== Configuration ==========
    print("\n[Step 1] Configuring benchmark...")
    
    # Choose configuration type
    benchmark_type = 'test'  
    
    if benchmark_type == 'quick':
        # Quick test for development
        config = BenchmarkConfig(
            recurrent_scales=[0.7, 1.0, 1.3],
            missing_fracs=[0.0, 0.3, 0.6],
            n_repeats=2,
            sim_time_ms=5000.0,
            discard_time_ms=1000.0,
            N_e=100,
            N_i=25,
            output_dir='benchmark_quick',
            device='cuda',
            seed_base=42,
        )
    elif benchmark_type == 'default':
        # Default benchmark
        config = BenchmarkConfig(
            recurrent_scales=[0.5, 0.75, 1.0, 1.25, 1.5],
            missing_fracs=[0.0, 0.2, 0.4, 0.6, 0.8],
            n_repeats=5,
            sim_time_ms=10000.0,
            discard_time_ms=1000.0,
            N_e=200,
            N_i=50,
            output_dir='benchmark_default',
            device='cuda',
            seed_base=42,
        )
    elif benchmark_type == 'large':
        # Large-scale benchmark
        config = BenchmarkConfig(
            recurrent_scales=[0.3, 0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.5, 1.7, 2.0],
            missing_fracs=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            n_repeats=10,
            sim_time_ms=20000.0,
            discard_time_ms=2000.0,
            N_e=500,
            N_i=125,
            output_dir='benchmark_large',
            device='cuda',
            seed_base=42,
        )
    elif benchmark_type == 'test':
        # test
        config = BenchmarkConfig(
            recurrent_scales=[20.0, 50.0, 100.0],
            missing_fracs=[0.0],
            n_repeats=1,
            sim_time_ms=10000.0,
            discard_time_ms=1000.0,
            N_e=500,
            N_i=125,
            output_dir='benchmark_test2',
            device='cuda',
            seed_base=42,
        )

    else:
        raise ValueError(f"Unknown benchmark type: {benchmark_type}")
    
    print(f"  Benchmark type: {benchmark_type}")
    print(f"  Output directory: {config.output_dir}")
    print(f"  Total simulations: {config.total_simulations}")
    print(f"  Network size: {config.N_e} E + {config.N_i} I")
    print(f"  Recurrent scales: {config.recurrent_scales}")
    print(f"  Missing fractions: {config.missing_fracs}")
    print(f"  Repeats per condition: {config.n_repeats}")
    
    # ========== Check if already exists ==========
    output_dir = Path(config.output_dir)
    summary_file = output_dir / 'summary.json'
    
    if summary_file.exists():
        print(f"\n⚠️  Benchmark results already exist at {output_dir}")
        response = input("  Do you want to (r)un again, (l)oad existing, or (q)uit? [r/l/q]: ")
        
        if response.lower() == 'q':
            print("Exiting...")
            return
        elif response.lower() == 'l':
            print("Loading existing results...")
            run_benchmark = False
        else:
            print("Running benchmark again (will overwrite)...")
            run_benchmark = True
    else:
        run_benchmark = True
    
    # ========== Run Benchmark ==========
    if run_benchmark:
        print("\n[Step 2] Running benchmark simulations...")
        print("-" * 70)
        
        runner = BenchmarkRunner(config)
        results = runner.run(verbose=True)
        
        print(f"\nCompleted {len(results)}/{config.total_simulations} simulations successfully")
        
        if len(results) < config.total_simulations:
            print(f"⚠️  Warning: {config.total_simulations - len(results)} simulations failed")
    else:
        print("\n[Step 2] Loading existing results...")
    
    # ========== Analyze Results ==========
    print("\n[Step 3] Analyzing results...")
    
    # Print summary statistics
    print_summary_statistics(str(summary_file))
    
    # ========== Visualizations ==========
    print("\n[Step 4] Creating visualizations...")
    
    # Heatmaps
    plot_benchmark_heatmaps(str(summary_file), config.output_dir)
    
    # Trend plots
    plot_firing_rate_trends(str(summary_file), config.output_dir)
    
    # ========== Export for Circuit Inference ==========
    print("\n[Step 5] Preparing data for circuit inference...")
    
    # Load full summary
    summary = load_benchmark_results(config.output_dir)
    
    print(f"  Data structure:")
    print(f"    - {len(summary['results'])} simulation directories")
    print(f"    - Each contains: spikes.npy, W.npy, mask.npy, meta.json")
    print(f"    - Ready for circuit inference evaluation")
    
    # Example: Show one simulation directory structure
    if summary['results']:
        example_dir = output_dir / summary['results'][0]['dir_name']
        print(f"\n  Example directory: {example_dir}")
        print(f"    Files:")
        for file in sorted(example_dir.iterdir()):
            size = file.stat().st_size / 1024  # KB
            print(f"      - {file.name:<20} ({size:>8.1f} KB)")
    
    # ========== Generate Analysis Report ==========
    print("\n[Step 6] Generating analysis report...")
    
    report_path = output_dir / 'analysis_report.txt'
    
    with open(report_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("MAT-SNN BENCHMARK ANALYSIS REPORT\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Configuration:\n")
        f.write(f"  Network: {config.N_e} E + {config.N_i} I neurons\n")
        f.write(f"  Simulation: {config.sim_time_ms} ms (discard {config.discard_time_ms} ms)\n")
        f.write(f"  Recurrent scales: {config.recurrent_scales}\n")
        f.write(f"  Missing fractions: {config.missing_fracs}\n")
        f.write(f"  Repeats: {config.n_repeats}\n")
        f.write(f"  Total simulations: {config.total_simulations}\n\n")
        
        f.write(f"Results Summary:\n")
        f.write(f"  Successful simulations: {len(summary['results'])}\n")
        
        all_rates_e = [r['mean_rate_exc'] for r in summary['results']]
        all_rates_i = [r['mean_rate_inh'] for r in summary['results']]
        all_lv_e = [r['mean_lv_exc'] for r in summary['results'] 
                   if not np.isnan(r['mean_lv_exc'])]
        
        f.write(f"\nFiring Rates:\n")
        f.write(f"  Excitatory: {np.mean(all_rates_e):.2f} ± {np.std(all_rates_e):.2f} Hz\n")
        f.write(f"    Range: [{np.min(all_rates_e):.2f}, {np.max(all_rates_e):.2f}] Hz\n")
        f.write(f"  Inhibitory: {np.mean(all_rates_i):.2f} ± {np.std(all_rates_i):.2f} Hz\n")
        f.write(f"    Range: [{np.min(all_rates_i):.2f}, {np.max(all_rates_i):.2f}] Hz\n")
        
        f.write(f"\nIrregularity (Lv):\n")
        f.write(f"  Excitatory: {np.mean(all_lv_e):.3f} ± {np.std(all_lv_e):.3f}\n")
        f.write(f"    Range: [{np.nanmin(all_lv_e):.3f}, {np.nanmax(all_lv_e):.3f}]\n")
        
        f.write(f"\n" + "="*70 + "\n")
        f.write("DATA ORGANIZATION\n")
        f.write("="*70 + "\n\n")
        
        f.write("Directory structure:\n")
        f.write(f"{config.output_dir}/\n")
        f.write(f"  ├── config.json          # Benchmark configuration\n")
        f.write(f"  ├── summary.json         # All simulation metadata\n")
        f.write(f"  ├── analysis_report.txt  # This file\n")
        f.write(f"  ├── benchmark_heatmaps.png\n")
        f.write(f"  ├── benchmark_trends.png\n")
        f.write(f"  └── rs_X.XX_miss_Y.YY_rep_Z/  # Individual simulations\n")
        f.write(f"      ├── meta.json        # Simulation metadata\n")
        f.write(f"      ├── spikes.npy       # [T, N] spike trains\n")
        f.write(f"      ├── W.npy            # [N, N] connectivity matrix\n")
        f.write(f"      ├── W_sparse.npz     # Sparse connectivity\n")
        f.write(f"      ├── mask.npy         # [N] observation mask\n")
        f.write(f"      ├── firing_rates.npy # [N] firing rates\n")
        f.write(f"      └── lv.npy           # [N] local variation\n\n")
        
        f.write("Next Steps:\n")
        f.write("  1. Use mat_snn.benchmark.CircuitInferenceEvaluator to evaluate inference methods\n")
        f.write("  2. See examples/05_benchmark_with_inference.py for example usage\n")
        f.write("  3. Implement your own inference algorithm and compare performance\n")
    
    print(f"  Report saved to: {report_path}")
    
    # ========== Summary ==========
    print("\n" + "="*70)
    print("BENCHMARK COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"\nResults saved to: {config.output_dir}")
    print(f"  - Heatmap visualizations")
    print(f"  - Trend analysis plots")
    print(f"  - Detailed analysis report")
    print(f"  - {len(summary['results'])} simulation datasets")
    print(f"\nReady for circuit inference evaluation!")
    print("="*70)


if __name__ == '__main__':
    main()