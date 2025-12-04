"""
Multi-GPU parallel benchmark runner.
"""

import torch
import torch.multiprocessing as mp
from pathlib import Path
from typing import List, Tuple, Dict
import numpy as np

from .runner import BenchmarkRunner
from .configs import BenchmarkConfig


class ParallelBenchmarkRunner:
    """
    Run benchmark across multiple GPUs in parallel.
    
    Strategy:
        - Split parameter combinations across GPUs
        - Each GPU runs independent simulations
        - Collect results at the end
    """
    
    def __init__(self, config: BenchmarkConfig, n_gpus: int = 4):
        """
        Args:
            config: Benchmark configuration
            n_gpus: Number of GPUs to use
        """
        self.config = config
        self.n_gpus = min(n_gpus, torch.cuda.device_count())
        
        if self.n_gpus == 0:
            raise RuntimeError("No CUDA devices available")
        
        print(f"Initializing parallel runner with {self.n_gpus} GPUs")
    
    def _split_tasks(self) -> List[List[Tuple[float, float, int]]]:
        """
        Split tasks (r_scale, missing_frac, rep) across GPUs.
        
        Returns:
            List of task lists, one per GPU
        """
        # Generate all tasks
        all_tasks = []
        for r_scale in self.config.recurrent_scales:
            for miss_frac in self.config.missing_fracs:
                for rep in range(self.config.n_repeats):
                    all_tasks.append((r_scale, miss_frac, rep))
        
        # Shuffle for load balancing
        np.random.shuffle(all_tasks)
        
        # Split into n_gpus chunks
        tasks_per_gpu = [[] for _ in range(self.n_gpus)]
        for i, task in enumerate(all_tasks):
            gpu_id = i % self.n_gpus
            tasks_per_gpu[gpu_id].append(task)
        
        return tasks_per_gpu
    
    @staticmethod
    def _worker(gpu_id: int, tasks: List[Tuple], config: BenchmarkConfig, output_dir: Path):
        """
        Worker function for a single GPU.
        
        Args:
            gpu_id: CUDA device ID
            tasks: List of (r_scale, missing_frac, rep) tuples
            config: Benchmark configuration
            output_dir: Output directory
        """
        # Set GPU
        torch.cuda.set_device(gpu_id)
        device = f'cuda:{gpu_id}'
        
        print(f"[GPU {gpu_id}] Starting with {len(tasks)} tasks")
        
        # Import here to avoid issues with multiprocessing
        from .runner import BenchmarkRunner
        
        # Create runner for this GPU
        gpu_config = BenchmarkConfig(
            recurrent_scales=config.recurrent_scales,
            missing_fracs=config.missing_fracs,
            n_repeats=config.n_repeats,
            sim_time_ms=config.sim_time_ms,
            discard_time_ms=config.discard_time_ms,
            N_e=config.N_e,
            N_i=config.N_i,
            device=device,
            output_dir=str(output_dir),
            seed_base=config.seed_base,
        )
        
        runner = BenchmarkRunner(gpu_config)
        
        # Run assigned tasks
        results = []
        for task_idx, (r_scale, miss_frac, rep) in enumerate(tasks):
            try:
                print(f"[GPU {gpu_id}] Task {task_idx+1}/{len(tasks)}: "
                      f"r={r_scale:.2f}, miss={miss_frac:.2f}, rep={rep}")
                
                metadata = runner._run_single_simulation(
                    r_scale=r_scale,
                    missing_frac=miss_frac,
                    rep=rep,
                )
                results.append(metadata)
                
            except Exception as e:
                print(f"[GPU {gpu_id}] ERROR in task {task_idx}: {e}")
        
        print(f"[GPU {gpu_id}] Completed {len(results)}/{len(tasks)} tasks")
        
        return results
    
    def run(self, verbose: bool = True) -> List[Dict]:
        """
        Run parallel benchmark across all GPUs.
        
        Returns:
            List of all simulation metadata
        """
        if verbose:
            print(f"\n{'='*70}")
            print(f"PARALLEL BENCHMARK: {self.n_gpus} GPUs")
            print(f"{'='*70}")
            print(f"Total tasks: {self.config.total_simulations}")
            print(f"Tasks per GPU: ~{self.config.total_simulations // self.n_gpus}")
            print(f"{'='*70}\n")
        
        # Split tasks
        tasks_per_gpu = self._split_tasks()
        
        for gpu_id, tasks in enumerate(tasks_per_gpu):
            print(f"GPU {gpu_id}: {len(tasks)} tasks")
        
        # Create output directory
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Launch workers
        mp.set_start_method('spawn', force=True)
        
        with mp.Pool(processes=self.n_gpus) as pool:
            # Map tasks to workers
            worker_args = [
                (gpu_id, tasks, self.config, output_dir)
                for gpu_id, tasks in enumerate(tasks_per_gpu)
            ]
            
            # Run in parallel
            results_per_gpu = pool.starmap(self._worker, worker_args)
        
        # Flatten results
        all_results = [r for gpu_results in results_per_gpu for r in gpu_results]
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"PARALLEL BENCHMARK COMPLETED")
            print(f"{'='*70}")
            print(f"Successful simulations: {len(all_results)}/{self.config.total_simulations}")
            print(f"{'='*70}\n")
        
        # Save summary
        from .runner import BenchmarkRunner
        runner = BenchmarkRunner(self.config)
        runner.results = all_results
        runner._save_summary()
        
        return all_results