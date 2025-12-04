"""
Batch visualize all simulations in a benchmark directory.
"""

import argparse
from pathlib import Path
import sys
from tqdm import tqdm
import subprocess


def main():
    parser = argparse.ArgumentParser(
        description='Batch visualize all simulations in benchmark'
    )
    parser.add_argument('benchmark_dir', type=str,
                       help='Benchmark directory (e.g., benchmark_quick)')
    parser.add_argument('--max-simulations', type=int, default=None,
                       help='Maximum number of simulations to visualize')
    parser.add_argument('--pattern', type=str, default='rs_*',
                       help='Pattern to match simulation directories')
    
    args = parser.parse_args()
    
    benchmark_dir = Path(args.benchmark_dir)
    
    if not benchmark_dir.exists():
        print(f"Error: Directory not found: {benchmark_dir}")
        return 1
    
    # Find all simulation directories
    sim_dirs = sorted(benchmark_dir.glob(args.pattern))
    
    if args.max_simulations:
        sim_dirs = sim_dirs[:args.max_simulations]
    
    print(f"Found {len(sim_dirs)} simulation directories")
    
    # Create output directory for figures
    figures_dir = benchmark_dir / 'figures'
    figures_dir.mkdir(exist_ok=True)
    
    print(f"Saving figures to: {figures_dir}")
    
    # Process each simulation
    failed = []
    
    for sim_dir in tqdm(sim_dirs, desc="Visualizing simulations"):
        try:
            # Call visualize_simulation.py as subprocess
            result = subprocess.run(
                [
                    sys.executable,
                    'scripts/visualize_simulation.py',
                    str(sim_dir),
                    '--save-dir', str(figures_dir),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            
            if result.returncode != 0:
                failed.append(sim_dir.name)
                print(f"\n⚠️  Failed: {sim_dir.name}")
                print(result.stderr[-200:])  # Last 200 chars of error
        
        except subprocess.TimeoutExpired:
            failed.append(sim_dir.name)
            print(f"\n⏱️  Timeout: {sim_dir.name}")
        
        except Exception as e:
            failed.append(sim_dir.name)
            print(f"\n❌ Error: {sim_dir.name}: {e}")
    
    # Summary
    print("\n" + "="*70)
    print("BATCH VISUALIZATION COMPLETE")
    print("="*70)
    print(f"Successful: {len(sim_dirs) - len(failed)}/{len(sim_dirs)}")
    
    if failed:
        print(f"\nFailed simulations:")
        for name in failed:
            print(f"  - {name}")
    
    print(f"\nFigures saved to: {figures_dir}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())