"""
Example 4b: Parallel benchmark sweep across multiple GPUs
"""

import torch
from mat_snn.benchmark import BenchmarkConfig, ParallelBenchmarkRunner


def main():
    # Check available GPUs
    n_gpus = torch.cuda.device_count()
    print(f"Available GPUs: {n_gpus}")
    
    for i in range(n_gpus):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    
    # Configuration
    config = BenchmarkConfig(
        # 大规模参数扫描（充分利用 GPU）
        recurrent_scales=[0.3, 0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.5, 1.7, 2.0],
        missing_fracs=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        n_repeats=10,
        
        # 更大的网络（GPU 可以处理）
        N_e=500,
        N_i=125,
        
        # 更长的仿真时间（获得更好的统计）
        sim_time_ms=20000.0,
        discard_time_ms=2000.0,
        
        output_dir='benchmark_parallel_h100',
        device='cuda',  # 会被 ParallelRunner 覆盖
        seed_base=42,
    )
    
    print(f"\nBenchmark Configuration:")
    print(f"  Total simulations: {config.total_simulations}")
    print(f"  Network size: {config.N_e + config.N_i} neurons")
    print(f"  Simulation time: {config.sim_time_ms} ms")
    print(f"  Expected time with 4 GPUs: ~{estimate_time(config, n_gpus)} minutes")
    
    # 运行并行 benchmark
    runner = ParallelBenchmarkRunner(config, n_gpus=n_gpus)
    results = runner.run(verbose=True)
    
    print(f"\nCompleted {len(results)} simulations")
    print(f"Results saved to: {config.output_dir}")


def estimate_time(config: BenchmarkConfig, n_gpus: int) -> float:
    """
    粗略估计运行时间（分钟）。
    
    基于经验：500 neurons, 20000 steps ~ 30 seconds per simulation on H100
    """
    time_per_sim = 0.5  # minutes
    total_sims = config.total_simulations
    parallel_time = (total_sims / n_gpus) * time_per_sim
    return parallel_time


if __name__ == '__main__':
    main()