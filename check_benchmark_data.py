"""
Diagnostic script to check benchmark data.
"""

import numpy as np
import json
from pathlib import Path

def check_simulation_data(sim_dir):
    """Check a single simulation directory."""
    sim_dir = Path(sim_dir)
    
    print(f"\nChecking: {sim_dir.name}")
    print("-" * 60)
    
    # Load metadata
    with open(sim_dir / 'meta.json', 'r') as f:
        meta = json.load(f)
    
    print(f"Metadata: r={meta['recurrent_scale']}, m={meta['missing_frac']}")
    
    # Load spikes
    if (sim_dir / 'spikes.npy').exists():
        spikes = np.load(sim_dir / 'spikes.npy')
        print(f"Spikes shape: {spikes.shape}")
        print(f"Spikes dtype: {spikes.dtype}")
        print(f"Spikes range: [{spikes.min():.2f}, {spikes.max():.2f}]")
        print(f"Total spikes: {spikes.sum()}")
        print(f"NaN count: {np.isnan(spikes).sum()}")
        print(f"Inf count: {np.isinf(spikes).sum()}")
    else:
        print("⚠️  spikes.npy not found!")
    
    # Load connectivity
    if (sim_dir / 'W.npy').exists():
        W = np.load(sim_dir / 'W.npy')
        print(f"W shape: {W.shape}")
        print(f"W dtype: {W.dtype}")
        print(f"W range: [{W.min():.2f}, {W.max():.2f}]")
        print(f"W nnz: {np.count_nonzero(W)}")
        print(f"W NaN count: {np.isnan(W).sum()}")
    else:
        print("⚠️  W.npy not found!")
    
    # Load mask
    if (sim_dir / 'mask.npy').exists():
        mask = np.load(sim_dir / 'mask.npy')
        print(f"Mask shape: {mask.shape}")
        print(f"Observed neurons: {mask.sum()}/{len(mask)}")
    else:
        print("⚠️  mask.npy not found!")
    
    return meta


# Check all simulations
benchmark_dir = Path('benchmark_test')

if not benchmark_dir.exists():
    print(f"ERROR: {benchmark_dir} not found!")
    exit(1)

sim_dirs = sorted([d for d in benchmark_dir.iterdir() if d.is_dir() and d.name.startswith('rs_')])

print(f"Found {len(sim_dirs)} simulation directories")

for sim_dir in sim_dirs:
    check_simulation_data(sim_dir)

# Check evaluation results
print("\n" + "=" * 60)
print("CHECKING EVALUATION RESULTS")
print("=" * 60)

eval_file = benchmark_dir / 'eval_correlation.json'
if eval_file.exists():
    with open(eval_file, 'r') as f:
        results = json.load(f)
    
    print(f"\nEvaluation file: {eval_file}")
    print(f"Keys: {list(results.keys())}")
    
    individual = results.get('individual_results', [])
    print(f"Number of results: {len(individual)}")
    
    if len(individual) > 0:
        print("\nFirst result keys:", list(individual[0].keys()))
        print("\nFirst result sample:")
        for key, value in list(individual[0].items())[:10]:
            print(f"  {key}: {value}")
        
        # Check for NaN values
        for i, res in enumerate(individual):
            r = res.get('r_scale', 'N/A')
            m = res.get('missing_frac', 'N/A')
            delta = res.get('delta', 'N/A')
            auc = res.get('roc_auc', 'N/A')
            
            print(f"\nResult {i}: r={r}, m={m}, delta={delta}, auc={auc}")
else:
    print(f"⚠️  {eval_file} not found!")