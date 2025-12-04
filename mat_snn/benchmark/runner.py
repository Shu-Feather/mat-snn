"""
Benchmark execution and data collection.
"""

import torch
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
from typing import Dict, Optional
import warnings

from ..core import (
    MATNeuronParams,
    RecurrentParams,
    MATNeuronCore,
    MATRecurrentCore,
    generate_connectivity,
    simulate_recurrent,
    spikes_to_times,
    compute_lv,
    compute_firing_rate,
)
from .configs import BenchmarkConfig


class BenchmarkRunner:
    """
    Execute benchmark simulations systematically.
    """
    
    def __init__(self, config: BenchmarkConfig):
        """
        Args:
            config: Benchmark configuration
        """
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else 'cpu')

        # self.batch_size = config.batch_size
        
        # Create output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save configuration
        config.save(str(self.output_dir / 'config.json'))
        
        # Results storage
        self.results = []
    
    def _get_neuron_params(self) -> MATNeuronParams:
        """Get neuron parameters (matching C++ defaults)."""
        return MATNeuronParams(
            tau_m_exc=20.0,
            tau_m_inh=10.0,
            E_L=-70.0,
            R_m=10.0,
            sigma_V=0.5,
            tau_E=1.0,
            tau_I=2.0,
            tau_bg=2.0,
            I_ext_exc=1.2,
            I_ext_inh=1.0,
            sigma_I_exc=0.3,
            sigma_I_inh=0.25,
            mat_tau=[10.0, 200.0],
            mat_A_exc=[1.5, 0.5],
            mat_A_inh=[3.0, 0.0],
            omega_exc=-55.0,
            omega_inh=-57.0,
            dt=self.config.dt,
        )
    
    def _get_recurrent_params(self, r_scale: float) -> RecurrentParams:
        """
        Get recurrent parameters with scaled feedback strength.
        
        Args:
            r_scale: Recurrent strength scaling factor
        
        Returns:
            RecurrentParams
        """
        return RecurrentParams(
            N_e=self.config.N_e,
            N_i=self.config.N_i,
            p_EE=0.125,
            p_EI=0.125,
            p_IE=0.25,
            p_II=0.25,
            W_E_mu=-1.0,
            W_E_sigma=0.5,
            W_I_mu=0.5,
            W_I_sigma=0.1,
            delay_E_min=3.0,
            delay_E_max=5.0,
            delay_I_min=2.0,
            delay_I_max=4.0,
            r_E=1.0 * r_scale,
            r_I=1.0 * r_scale,
            max_delay_ms=10.0,
        )
    
    def _run_single_simulation(
        self,
        r_scale: float,
        missing_frac: float,
        rep: int,
    ) -> Dict:
        """
        Run a single simulation.
        
        Args:
            r_scale: Recurrent strength scale
            missing_frac: Missing neuron fraction
            rep: Repetition index
        
        Returns:
            Metadata dictionary
        """
        # Create output directory for this simulation
        dir_name = f"rs_{r_scale:.2f}_miss_{missing_frac:.2f}_rep_{rep}"
        sim_dir = self.output_dir / dir_name
        sim_dir.mkdir(parents=True, exist_ok=True)
        
        # Get parameters
        neuron_params = self._get_neuron_params()
        recurrent_params = self._get_recurrent_params(r_scale)
        
        # Unique seed for this simulation
        seed = self.config.seed_base + hash((r_scale, missing_frac, rep)) % 10000
        
        # Generate connectivity
        conn = generate_connectivity(
            recurrent_params,
            device=self.device,
            seed=seed,
        )
        
        # Create network
        neuron_core = MATNeuronCore(neuron_params, device=self.device)
        network = MATRecurrentCore(
            neuron_core=neuron_core,
            conn=conn,
            params=recurrent_params,
            device=self.device,
        )
        
        # Reset and initialize
        network.reset_state(batch_size=1)
        network.set_spike_in_ringbuffer(prob=0.05)
        
        # Run simulation
        results = simulate_recurrent(
            core=network,
            T_steps=self.config.T_total,
            record_spikes=True,
            record_V=False,
            record_I=False,
            discard_steps=self.config.T_discard,
            training=False,
            verbose=False,
        )
        
        # Extract results
        spikes = results['spikes'][:, 0, :].cpu().numpy()  # [T, N]
        firing_rates = results['firing_rates'][0, :].cpu().numpy()  # [N]
        
        N = recurrent_params.N
        N_e = recurrent_params.N_e
        
        # Create observation mask (subsample neurons)
        np.random.seed(seed + 1000)
        n_observed = int(N * (1 - missing_frac))
        if n_observed < N:
            observed_indices = np.random.choice(N, size=n_observed, replace=False)
            observed_indices = np.sort(observed_indices)
        else:
            observed_indices = np.arange(N)
        
        mask = np.zeros(N, dtype=bool)
        mask[observed_indices] = True
        
        # Compute Lv
        spike_times_list = spikes_to_times(
            torch.from_numpy(spikes),
            dt=neuron_params.dt
        )
        lv_values = compute_lv(spike_times_list, discard_time=0.0)
        
        # Save data
        if self.config.save_full_spikes:
            np.save(sim_dir / 'spikes.npy', spikes)
        
        np.save(sim_dir / 'mask.npy', mask)
        np.save(sim_dir / 'firing_rates.npy', firing_rates)
        np.save(sim_dir / 'lv.npy', lv_values)
        
        # Save connectivity if requested
        if self.config.save_connectivity:
            W_full = self._extract_connectivity_matrix(conn, N, N_e)
            np.save(sim_dir / 'W.npy', W_full)
            
            # Also save sparse format
            np.savez(
                sim_dir / 'W_sparse.npz',
                pre_idx=conn['pre_idx'].cpu().numpy(),
                post_idx=conn['post_idx'].cpu().numpy(),
                w=conn['w'].cpu().numpy(),
                is_excit=conn['is_excit'].cpu().numpy(),
                delay_step=conn['delay_step'].cpu().numpy(),
            )
        
        # Compute statistics
        lv_exc = lv_values[:N_e]
        lv_inh = lv_values[N_e:]
        
        metadata = {
            'dir_name': dir_name,
            'recurrent_scale': r_scale,
            'missing_frac': missing_frac,
            'rep': rep,
            'r_E': recurrent_params.r_E,
            'r_I': recurrent_params.r_I,
            'N_e': N_e,
            'N_i': recurrent_params.N_i,
            'N_observed': n_observed,
            'seed': seed,
            'n_connections': conn['E'],
            'mean_rate_exc': float(firing_rates[:N_e].mean()),
            'std_rate_exc': float(firing_rates[:N_e].std()),
            'mean_rate_inh': float(firing_rates[N_e:].mean()),
            'std_rate_inh': float(firing_rates[N_e:].std()),
            'mean_lv_exc': float(np.nanmean(lv_exc)),
            'std_lv_exc': float(np.nanstd(lv_exc)),
            'mean_lv_inh': float(np.nanmean(lv_inh)),
            'std_lv_inh': float(np.nanstd(lv_inh)),
        }
        
        # Save metadata
        with open(sim_dir / 'meta.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return metadata
    
    def _extract_connectivity_matrix(
        self,
        conn: Dict,
        N: int,
        N_e: int,
    ) -> np.ndarray:
        """
        Extract full connectivity matrix from sparse representation.
        
        Args:
            conn: Connectivity dictionary
            N: Total number of neurons
            N_e: Number of excitatory neurons
        
        Returns:
            W: [N, N] connectivity matrix (excitatory positive, inhibitory negative)
        """
        W = np.zeros((N, N))
        
        pre_idx = conn['pre_idx'].cpu().numpy()
        post_idx = conn['post_idx'].cpu().numpy()
        w = conn['w'].cpu().numpy()
        is_excit = conn['is_excit'].cpu().numpy()
        
        for i in range(len(pre_idx)):
            sign = 1.0 if is_excit[i] else -1.0
            W[post_idx[i], pre_idx[i]] = sign * w[i]
        
        return W
    
    def run(self, verbose: bool = True) -> list:
        """
        Run full benchmark sweep.
        
        Args:
            verbose: Print progress
        
        Returns:
            List of metadata dictionaries
        """
        total_sims = self.config.total_simulations
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"BENCHMARK PARAMETER SWEEP")
            print(f"{'='*70}")
            print(f"Recurrent scales: {self.config.recurrent_scales}")
            print(f"Missing fractions: {self.config.missing_fracs}")
            print(f"Repeats per condition: {self.config.n_repeats}")
            print(f"Total simulations: {total_sims}")
            print(f"Network size: {self.config.N_e} E + {self.config.N_i} I")
            print(f"Simulation time: {self.config.sim_time_ms} ms")
            print(f"Device: {self.device}")
            print(f"Output: {self.output_dir}")
            print(f"{'='*70}\n")
        
        # Create progress bar
        pbar = tqdm(total=total_sims, desc="Running simulations") if verbose else None
        
        # Run all simulations
        sim_count = 0
        for r_scale in self.config.recurrent_scales:
            for missing_frac in self.config.missing_fracs:
                for rep in range(self.config.n_repeats):
                    sim_count += 1
                    
                    if verbose and pbar:
                        pbar.set_postfix({
                            'r': f'{r_scale:.2f}',
                            'miss': f'{missing_frac:.2f}',
                            'rep': rep
                        })
                    
                    try:
                        metadata = self._run_single_simulation(
                            r_scale=r_scale,
                            missing_frac=missing_frac,
                            rep=rep,
                        )
                        self.results.append(metadata)
                        
                    except Exception as e:
                        if verbose:
                            print(f"\nERROR in simulation {sim_count}: {e}")
                        warnings.warn(f"Simulation failed: {e}")
                    
                    if pbar:
                        pbar.update(1)
        
        if pbar:
            pbar.close()
        
        # Save summary
        self._save_summary()
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"Benchmark complete!")
            print(f"Successful simulations: {len(self.results)}/{total_sims}")
            print(f"Results saved to: {self.output_dir}")
            print(f"{'='*70}\n")
        
        return self.results
    
    def _save_summary(self):
        """Save summary of all results."""
        summary = {
            'config': self.config.to_dict(),
            'n_simulations': len(self.results),
            'results': self.results,
        }
        
        summary_path = self.output_dir / 'summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)


def load_benchmark_results(output_dir: str) -> Dict:
    """
    Load benchmark results from directory.
    
    Args:
        output_dir: Directory containing benchmark results
    
    Returns:
        Dictionary with config and results
    """
    output_dir = Path(output_dir)
    
    # Load summary
    summary_path = output_dir / 'summary.json'
    with open(summary_path, 'r') as f:
        summary = json.load(f)
    
    return summary


def load_simulation_data(sim_dir: str) -> Dict:
    """
    Load data from a single simulation directory.
    
    Args:
        sim_dir: Path to simulation directory
    
    Returns:
        Dictionary with all simulation data
    """
    sim_dir = Path(sim_dir)
    
    # Load metadata
    with open(sim_dir / 'meta.json', 'r') as f:
        metadata = json.load(f)
    
    # Load numpy arrays
    data = metadata.copy()
    
    if (sim_dir / 'spikes.npy').exists():
        data['spikes'] = np.load(sim_dir / 'spikes.npy')
    
    data['mask'] = np.load(sim_dir / 'mask.npy')
    data['firing_rates'] = np.load(sim_dir / 'firing_rates.npy')
    data['lv'] = np.load(sim_dir / 'lv.npy')
    
    if (sim_dir / 'W.npy').exists():
        data['W'] = np.load(sim_dir / 'W.npy')
    
    if (sim_dir / 'W_sparse.npz').exists():
        sparse_data = np.load(sim_dir / 'W_sparse.npz')
        data['W_sparse'] = {
            'pre_idx': sparse_data['pre_idx'],
            'post_idx': sparse_data['post_idx'],
            'w': sparse_data['w'],
            'is_excit': sparse_data['is_excit'],
            'delay_step': sparse_data['delay_step'],
        }
    
    return data