"""
Compare performance between original and optimized implementations.
"""

import torch
import numpy as np
from time import time

from mat_snn.core import (
    MATNeuronParams,
    RecurrentParams,
    MATNeuronCore,
    MATRecurrentCore,
    generate_connectivity,
    simulate_recurrent,
)
from mat_snn.core.neuron_optimized import MATNeuronOptimized
from mat_snn.core.recurrent_optimized import (
    MATRecurrentOptimized,
    generate_connectivity_optimized,
)
from mat_snn.core.simulate_optimized import simulate_recurrent_optimized


def benchmark_single_config(
    N_e: int,
    N_i: int,
    T_steps: int,
    batch_size: int,
    device: str,
    use_optimized: bool,
    n_repeats: int = 3,
):
    """
    Benchmark a single configuration.
    
    Returns:
        dict with timing results
    """
    print(f"\n{'='*70}")
    print(f"Configuration: N={N_e+N_i}, T={T_steps}, batch={batch_size}, device={device}")
    print(f"Implementation: {'Optimized' if use_optimized else 'Original'}")
    print(f"{'='*70}")
    
    # Parameters
    neuron_params = MATNeuronParams(
        tau_m_exc=20.0,
        tau_m_inh=10.0,
        E_L=-70.0,
        R_m=10.0,
        sigma_V=0.5,
        dt=0.1,
    )
    
    recurrent_params = RecurrentParams(
        N_e=N_e,
        N_i=N_i,
        p_EE=0.1,
        p_EI=0.1,
        p_IE=0.2,
        p_II=0.2,
        r_E=0.5,
        r_I=0.5,
    )
    
    device_obj = torch.device(device)
    
    # Setup
    setup_start = time()
    
    if use_optimized:
        conn = generate_connectivity_optimized(
            recurrent_params, device=device_obj, seed=42
        )
        neuron_core = MATNeuronOptimized(
            neuron_params, step_mode='s', device=device_obj
        )
        network = MATRecurrentOptimized(
            neuron_core, conn, recurrent_params, device=device_obj
        )
    else:
        conn = generate_connectivity(
            recurrent_params, device=device_obj, seed=42
        )
        neuron_core = MATNeuronCore(neuron_params, device=device_obj)
        network = MATRecurrentCore(
            neuron_core, conn, recurrent_params, device=device_obj
        )
    
    setup_time = time() - setup_start
    print(f"Setup time: {setup_time:.3f}s")
    
    # Warmup
    print("Warming up...")
    network.reset_state(batch_size=batch_size)
    if use_optimized:
        simulate_recurrent_optimized(
            network, T_steps=100, record_spikes=False, verbose=False
        )
    else:
        simulate_recurrent(
            network, T_steps=100, record_spikes=False, verbose=False
        )
    
    if device == 'cuda':
        torch.cuda.synchronize()
    
    # Benchmark
    times = []
    
    for rep in range(n_repeats):
        print(f"Run {rep+1}/{n_repeats}...")
        
        network.reset_state(batch_size=batch_size)
        
        if device == 'cuda':
            torch.cuda.synchronize()
        
        start = time()
        
        if use_optimized:
            results = simulate_recurrent_optimized(
                network, T_steps=T_steps, record_spikes=True, verbose=False
            )
        else:
            results = simulate_recurrent(
                network, T_steps=T_steps, record_spikes=True, verbose=False
            )
        
        if device == 'cuda':
            torch.cuda.synchronize()
        
        elapsed = time() - start
        times.append(elapsed)
        
        print(f"  Time: {elapsed:.3f}s ({T_steps/elapsed:.1f} steps/s)")
    
    # Statistics
    mean_time = np.mean(times)
    std_time = np.std(times)
    steps_per_sec = T_steps / mean_time
    
    print(f"\nResults ({n_repeats} runs):")
    print(f"  Mean time: {mean_time:.3f} ± {std_time:.3f}s")
    print(f"  Steps/sec: {steps_per_sec:.1f}")
    
    # Memory usage
    if device == 'cuda':
        mem_allocated = torch.cuda.max_memory_allocated(device_obj) / 1e9
        mem_reserved = torch.cuda.max_memory_reserved(device_obj) / 1e9
        print(f"  GPU memory: {mem_allocated:.2f} GB allocated, {mem_reserved:.2f} GB reserved")
        torch.cuda.reset_peak_memory_stats()
    
    return {
        'mean_time': mean_time,
        'std_time': std_time,
        'steps_per_sec': steps_per_sec,
        'setup_time': setup_time,
    }


def main():
    print("="*70)
    print("MAT-SNN PERFORMANCE BENCHMARK")
    print("="*70)
    
    # Check available devices
    has_cuda = torch.cuda.is_available()
    print(f"\nCUDA available: {has_cuda}")
    
    if has_cuda:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Test configurations
    configs = [
        # (N_e, N_i, T_steps, batch_size, name)
        (100, 25, 5000, 1, "Small"),
        (200, 50, 10000, 1, "Medium"),
        (500, 125, 10000, 1, "Large"),
    ]
    
    if has_cuda:
        configs.append((1000, 250, 10000, 1, "Very Large (GPU only)"))
    
    results = {}
    
    for N_e, N_i, T_steps, batch_size, name in configs:
        print(f"\n\n{'#'*70}")
        print(f"# {name}: {N_e}E + {N_i}I, {T_steps} steps")
        print(f"{'#'*70}")
        
        # CPU - Original
        if N_e + N_i <= 500:  # Skip large networks on CPU
            key = f"{name}_CPU_Original"
            results[key] = benchmark_single_config(
                N_e, N_i, T_steps, batch_size, 'cpu', use_optimized=False, n_repeats=2
            )
        
        # CPU - Optimized
        if N_e + N_i <= 500:
            key = f"{name}_CPU_Optimized"
            results[key] = benchmark_single_config(
                N_e, N_i, T_steps, batch_size, 'cpu', use_optimized=True, n_repeats=2
            )
        
        if has_cuda:
            # GPU - Original
            key = f"{name}_GPU_Original"
            results[key] = benchmark_single_config(
                N_e, N_i, T_steps, batch_size, 'cuda', use_optimized=False, n_repeats=3
            )
            
            # GPU - Optimized
            key = f"{name}_GPU_Optimized"
            results[key] = benchmark_single_config(
                N_e, N_i, T_steps, batch_size, 'cuda', use_optimized=True, n_repeats=3
            )
    
    # Summary
    print(f"\n\n{'='*70}")
    print("PERFORMANCE SUMMARY")
    print(f"{'='*70}\n")
    
    print(f"{'Configuration':<30} {'Time (s)':<15} {'Steps/s':<15} {'Speedup':<10}")
    print("-"*70)
    
    for config_name in ["Small", "Medium", "Large"]:
        if has_cuda:
            # CPU Original
            key_cpu_orig = f"{config_name}_CPU_Original"
            if key_cpu_orig in results:
                r = results[key_cpu_orig]
                print(f"{key_cpu_orig:<30} {r['mean_time']:<15.3f} {r['steps_per_sec']:<15.1f} {'1.0x':<10}")
            
            # CPU Optimized
            key_cpu_opt = f"{config_name}_CPU_Optimized"
            if key_cpu_opt in results:
                r = results[key_cpu_opt]
                speedup = results[key_cpu_orig]['mean_time'] / r['mean_time'] if key_cpu_orig in results else 1.0
                print(f"{key_cpu_opt:<30} {r['mean_time']:<15.3f} {r['steps_per_sec']:<15.1f} {speedup:<10.2f}x")
            
            # GPU Original
            key_gpu_orig = f"{config_name}_GPU_Original"
            if key_gpu_orig in results:
                r = results[key_gpu_orig]
                speedup = results[key_cpu_orig]['mean_time'] / r['mean_time'] if key_cpu_orig in results else 1.0
                print(f"{key_gpu_orig:<30} {r['mean_time']:<15.3f} {r['steps_per_sec']:<15.1f} {speedup:<10.2f}x")
            
            # GPU Optimized
            key_gpu_opt = f"{config_name}_GPU_Optimized"
            if key_gpu_opt in results:
                r = results[key_gpu_opt]
                speedup = results[key_cpu_orig]['mean_time'] / r['mean_time'] if key_cpu_orig in results else 1.0
                print(f"{key_gpu_opt:<30} {r['mean_time']:<15.3f} {r['steps_per_sec']:<15.1f} {speedup:<10.2f}x")
            
            print("-"*70)
    
    print("\n" + "="*70)
    print("BENCHMARK COMPLETED")
    print("="*70)


if __name__ == '__main__':
    main()