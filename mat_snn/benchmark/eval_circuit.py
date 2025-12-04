"""
Circuit inference evaluation interface with comprehensive metrics.

This module provides a standard interface for evaluating circuit inference
algorithms on benchmark data, implementing the full metrics suite:
    - Δ(r,m): Normalized weight error
    - Δ_b, Δ_v, θ_b: Bias-variance decomposition
    - AUC(r,m): Connection detection
    - SignAcc(r,m): E/I classification
"""

import numpy as np
from pathlib import Path
from typing import Dict, Callable, Optional, List, Tuple
import warnings
import json

from .metrics import (
    compute_normalized_error,
    compute_bias_variance_decomposition,
    compute_bias_angle,
    compute_connection_detection_auc,
    compute_sign_accuracy,
    compute_ei_specific_sign_accuracy,
    compute_rank_correlation,
    compute_pearson_correlation,
    aggregate_multiple_trials,
    MetricsAggregator,
)


class CircuitInferenceEvaluator:
    """
    Evaluate circuit inference methods on benchmark data.
    
    Implements comprehensive metrics suite for (r, m) parameter sweep.
    """
    
    def __init__(
        self,
        sim_dir: str,
        load_neuron_types: bool = True,
        rescale_estimates: bool = True,
    ):
        """
        Args:
            sim_dir: Path to simulation directory
            load_neuron_types: If True, load E/I neuron type information
            rescale_estimates: If True, apply optimal rescaling to W_hat
        """
        from .runner import load_simulation_data
        
        self.sim_dir = Path(sim_dir)
        self.data = load_simulation_data(sim_dir)
        self.rescale_estimates = rescale_estimates
        
        # Extract key data
        self.spikes = self.data.get('spikes')  # [T, N]
        self.W_true = self.data.get('W')  # [N, N]
        self.mask = self.data['mask']  # [N] bool array
        self.meta = self.data.get('meta', {})
        
        self.N = len(self.mask)
        self.N_observed = int(self.mask.sum())
        
        # Extract (r, m) parameters from metadata
        self.r_scale = self.meta.get('r_scale') or self.meta.get('recurrent_scale', np.nan)
        self.missing_frac = self.meta.get('missing_frac', np.nan)
        
        # Load neuron types if available
        self.neuron_types = None  # [N] array: 1 for E, 0 for I
        if load_neuron_types:
            N_e = self.meta.get('N_e', None)
            if N_e is not None:
                self.neuron_types = np.zeros(self.N, dtype=int)
                self.neuron_types[:N_e] = 1  # First N_e are excitatory
        
        # Get observed data
        if self.spikes is not None:
            self.spikes_observed = self.spikes[:, self.mask]
        else:
            self.spikes_observed = None
        
        if self.W_true is not None:
            # Ground truth for observed-to-observed connections
            self.W_true_observed = self.W_true[np.ix_(self.mask, self.mask)]
            
            # Neuron types for observed neurons
            if self.neuron_types is not None:
                self.types_observed = self.neuron_types[self.mask]
            else:
                self.types_observed = None
        else:
            self.W_true_observed = None
            self.types_observed = None
    
    def evaluate_method(
        self,
        inference_fn: Callable,
        inference_kwargs: Optional[Dict] = None,
        compute_type_specific: bool = True,
    ) -> Dict[str, float]:
        """
        Evaluate a circuit inference method on this simulation.
        
        Args:
            inference_fn: Function that takes spikes and returns W_inferred
                         Signature: fn(spikes, **kwargs) -> W_inferred [N_obs, N_obs]
            inference_kwargs: Additional kwargs for inference_fn
            compute_type_specific: If True and neuron types available,
                                  compute type-specific metrics
        
        Returns:
            Dictionary of evaluation metrics including:
                - delta: Normalized weight error
                - roc_auc, pr_auc: Connection detection
                - sign_accuracy: E/I classification
                - spearman_rho, pearson_r: Structural correlations
                - (r, m) metadata
        """
        if self.spikes_observed is None:
            raise ValueError("No spike data available")
        
        if self.W_true_observed is None:
            raise ValueError("No ground truth connectivity available")
        
        inference_kwargs = inference_kwargs or {}
        
        # Run inference
        W_inferred = inference_fn(self.spikes_observed, **inference_kwargs)
        
        # Validate shape
        expected_shape = (self.N_observed, self.N_observed)
        if W_inferred.shape != expected_shape:
            raise ValueError(
                f"Inferred W has shape {W_inferred.shape}, "
                f"expected {expected_shape}"
            )
        
        # Compute all metrics
        metrics = self._compute_all_metrics(
            W_inferred,
            compute_type_specific=compute_type_specific,
        )
        
        # Add metadata
        metrics['r_scale'] = self.r_scale
        metrics['missing_frac'] = self.missing_frac
        metrics['N_observed'] = self.N_observed
        metrics['N_total'] = self.N
        
        return metrics
    
    def _compute_all_metrics(
        self,
        W_inferred: np.ndarray,
        compute_type_specific: bool = True,
    ) -> Dict[str, float]:
        """
        Compute all metrics for a single inferred connectivity matrix.
        
        Args:
            W_inferred: Inferred connectivity [N_obs, N_obs]
            compute_type_specific: Whether to compute type-specific metrics
        
        Returns:
            Dictionary of all metrics
        """
        metrics = {}
        
        # 1. Weight error (Δ)
        weight_result = compute_normalized_error(
            self.W_true_observed,
            W_inferred,
            rescale=self.rescale_estimates,
        )
        metrics['delta'] = weight_result['delta']
        metrics['alpha'] = weight_result['alpha']
        metrics['error_raw'] = weight_result['error_raw']
        metrics['norm_true'] = weight_result['norm_true']
        
        # 2. Connection detection (AUC)
        auc_result = compute_connection_detection_auc(
            self.W_true_observed,
            W_inferred,
            exclude_diagonal=True,
        )
        metrics['roc_auc'] = auc_result['roc_auc']
        metrics['pr_auc'] = auc_result['pr_auc']
        metrics['n_positive'] = auc_result['n_positive']
        metrics['n_negative'] = auc_result['n_negative']
        metrics['sparsity'] = auc_result['sparsity']
        
        # 3. Sign accuracy
        sign_result = compute_sign_accuracy(
            self.W_true_observed,
            W_inferred,
            exclude_diagonal=True,
        )
        metrics['sign_accuracy'] = sign_result['sign_accuracy']
        metrics['sign_accuracy_exc'] = sign_result['sign_accuracy_exc']
        metrics['sign_accuracy_inh'] = sign_result['sign_accuracy_inh']
        metrics['n_connections'] = sign_result['n_connections']
        
        # 4. Structural correlations
        spearman_result = compute_rank_correlation(
            self.W_true_observed,
            W_inferred,
            exclude_diagonal=True,
        )
        metrics['spearman_rho'] = spearman_result['rho']
        metrics['spearman_pvalue'] = spearman_result['pvalue']
        
        pearson_result = compute_pearson_correlation(
            self.W_true_observed,
            W_inferred,
            exclude_diagonal=True,
        )
        metrics['pearson_r'] = pearson_result['r']
        metrics['pearson_pvalue'] = pearson_result['pvalue']
        metrics['r_squared'] = pearson_result['r_squared']
        
        # 5. Type-specific metrics (if neuron types available)
        if compute_type_specific and self.types_observed is not None:
            # Type-specific sign accuracy
            type_sign_result = compute_ei_specific_sign_accuracy(
                self.W_true_observed,
                W_inferred,
                self.types_observed,
                exclude_diagonal=True,
            )
            metrics.update(type_sign_result)
            
            # Type-specific correlations
            from .metrics.structural_metrics import compute_weight_correlation_by_type
            type_corr_result = compute_weight_correlation_by_type(
                self.W_true_observed,
                W_inferred,
                self.types_observed,
                exclude_diagonal=True,
            )
            metrics.update(type_corr_result)
        
        return metrics
    
    def evaluate_method_multiple_trials(
        self,
        inference_fn: Callable,
        n_trials: int = 10,
        inference_kwargs: Optional[Dict] = None,
        different_seeds: bool = True,
        seed_base: int = 42,
    ) -> Dict[str, any]:
        """
        Evaluate inference method with multiple trials to compute bias-variance.
        
        Args:
            inference_fn: Inference function
            n_trials: Number of trials
            inference_kwargs: Kwargs for inference function
            different_seeds: If True, use different random seeds for each trial
            seed_base: Base seed for random number generation
        
        Returns:
            Dictionary with:
                'trial_results': List of per-trial metrics
                'aggregated': Aggregated metrics including Δ_b, Δ_v, θ_b
        """
        if self.spikes_observed is None or self.W_true_observed is None:
            raise ValueError("Missing data")
        
        inference_kwargs = inference_kwargs or {}
        
        # Run multiple trials
        W_inferred_list = []
        trial_results = []
        
        for trial in range(n_trials):
            # Optionally set different seed
            if different_seeds:
                kwargs = inference_kwargs.copy()
                kwargs['seed'] = seed_base + trial
            else:
                kwargs = inference_kwargs
            
            # Run inference
            W_inferred = inference_fn(self.spikes_observed, **kwargs)
            
            if W_inferred.shape != (self.N_observed, self.N_observed):
                raise ValueError(f"Trial {trial}: incorrect shape {W_inferred.shape}")
            
            W_inferred_list.append(W_inferred)
            
            # Compute individual metrics
            metrics = self._compute_all_metrics(W_inferred, compute_type_specific=False)
            metrics['trial'] = trial
            trial_results.append(metrics)
        
        # Compute aggregated metrics with bias-variance decomposition
        aggregated = aggregate_multiple_trials(
            self.W_true_observed,
            W_inferred_list,
            rescale=self.rescale_estimates,
            exclude_diagonal=True,
            neuron_types=self.types_observed,
        )
        
        # Add metadata
        aggregated['r_scale'] = self.r_scale
        aggregated['missing_frac'] = self.missing_frac
        aggregated['N_observed'] = self.N_observed
        aggregated['N_total'] = self.N
        
        return {
            'trial_results': trial_results,
            'aggregated': aggregated,
        }


def evaluate_on_benchmark(
    benchmark_dir: str,
    inference_fn: Callable,
    inference_kwargs: Optional[Dict] = None,
    filter_fn: Optional[Callable[[Dict], bool]] = None,
    n_trials_per_condition: int = 1,
    verbose: bool = True,
    save_results: bool = True,
    output_file: Optional[str] = None,
) -> Dict:
    """
    Evaluate inference method on entire benchmark.
    
    Args:
        benchmark_dir: Path to benchmark results directory
        inference_fn: Inference function
        inference_kwargs: Kwargs for inference function
        filter_fn: Optional function to filter which simulations to evaluate
                   Signature: fn(metadata) -> bool
        n_trials_per_condition: Number of inference trials per simulation
        verbose: Print progress
        save_results: Whether to save results to JSON
        output_file: Path to output file (default: benchmark_dir/eval_results.json)
    
    Returns:
        Dictionary with:
            'individual_results': List of per-simulation results
            'summary_by_condition': Aggregated results by (r, m)
            'config': Evaluation configuration
    """
    from .runner import load_benchmark_results
    from tqdm import tqdm
    import pandas as pd
    
    # Load benchmark summary
    summary = load_benchmark_results(benchmark_dir)
    results_list = summary['results']
    
    # Filter results if requested
    if filter_fn is not None:
        results_list = [r for r in results_list if filter_fn(r)]
    
    if verbose:
        print(f"Evaluating on {len(results_list)} simulations...")
        print(f"Trials per condition: {n_trials_per_condition}")
    
    # Evaluate each simulation
    individual_results = []
    
    iterator = tqdm(results_list, desc="Evaluating") if verbose else results_list
    
    for result in iterator:
        sim_dir = Path(benchmark_dir) / result['dir_name']
        
        try:
            evaluator = CircuitInferenceEvaluator(
                str(sim_dir),
                load_neuron_types=True,
                rescale_estimates=True,
            )
            
            if n_trials_per_condition > 1:
                # Multiple trials: compute bias-variance
                eval_result = evaluator.evaluate_method_multiple_trials(
                    inference_fn,
                    n_trials=n_trials_per_condition,
                    inference_kwargs=inference_kwargs,
                )
                
                # Store aggregated metrics
                metrics = eval_result['aggregated']
                metrics['dir_name'] = result['dir_name']
                metrics['has_bias_variance'] = True
                
            else:
                # Single trial
                metrics = evaluator.evaluate_method(
                    inference_fn,
                    inference_kwargs=inference_kwargs,
                )
                metrics['dir_name'] = result['dir_name']
                metrics['has_bias_variance'] = False
            
            individual_results.append(metrics)
            
        except Exception as e:
            if verbose:
                print(f"\nError evaluating {result['dir_name']}: {e}")
            warnings.warn(f"Evaluation failed for {result['dir_name']}: {e}")
            continue
    
    if verbose:
        print(f"\nSuccessfully evaluated {len(individual_results)} simulations")
    
    # Aggregate by (r, m) condition
    summary_by_condition = aggregate_by_condition(individual_results)
    
    # Compile final results
    final_results = {
        'individual_results': individual_results,
        'summary_by_condition': summary_by_condition,
        'config': {
            'benchmark_dir': str(benchmark_dir),
            'n_simulations_evaluated': len(individual_results),
            'n_trials_per_condition': n_trials_per_condition,
            'rescale_estimates': True,
        },
    }
    
    # Save results
    if save_results:
        if output_file is None:
            output_file = Path(benchmark_dir) / 'eval_results.json'
        else:
            output_file = Path(output_file)
        
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            # Convert numpy types to native Python for JSON serialization
            json_safe_results = make_json_serializable(final_results)
            json.dump(json_safe_results, f, indent=2)
        
        if verbose:
            print(f"Results saved to: {output_file}")
    
    return final_results


def aggregate_by_condition(results_list: List[Dict]) -> Dict:
    """
    Aggregate metrics by (r, m) condition.
    
    Args:
        results_list: List of evaluation results
    
    Returns:
        Dictionary mapping (r, m) to aggregated metrics
    """
    import pandas as pd
    
    if len(results_list) == 0:
        return {}
    
    # Convert to DataFrame for easy grouping
    df = pd.DataFrame(results_list)
    
    # Group by (r_scale, missing_frac)
    grouped = df.groupby(['r_scale', 'missing_frac'])
    
    summary = {}
    
    for (r, m), group in grouped:
        condition_key = f"r_{r:.2f}_m_{m:.2f}"
        
        # Compute statistics for each metric
        condition_summary = {
            'r_scale': r,
            'missing_frac': m,
            'n_simulations': len(group),
        }
        
        # Define metrics to aggregate
        metric_keys = [
            'delta', 'roc_auc', 'pr_auc', 'sign_accuracy',
            'spearman_rho', 'pearson_r',
            'delta_b', 'delta_v', 'theta_b',
        ]
        
        for key in metric_keys:
            if key in group.columns:
                values = group[key].dropna()
                if len(values) > 0:
                    condition_summary[f'{key}_mean'] = float(values.mean())
                    condition_summary[f'{key}_std'] = float(values.std())
                    condition_summary[f'{key}_median'] = float(values.median())
                    condition_summary[f'{key}_min'] = float(values.min())
                    condition_summary[f'{key}_max'] = float(values.max())
                else:
                    condition_summary[f'{key}_mean'] = np.nan
                    condition_summary[f'{key}_std'] = np.nan
                    condition_summary[f'{key}_median'] = np.nan
                    condition_summary[f'{key}_min'] = np.nan
                    condition_summary[f'{key}_max'] = np.nan
        
        summary[condition_key] = condition_summary
    
    return summary


def make_json_serializable(obj):
    """
    Recursively convert numpy types to Python native types for JSON serialization.
    
    Args:
        obj: Object to convert
    
    Returns:
        JSON-serializable version of obj
    """
    if isinstance(obj, dict):
        return {key: make_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [make_json_serializable(item) for item in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, (np.nan.__class__, type(None))):
        return None
    else:
        return obj


def create_metrics_heatmap_data(
    results: Dict,
    metric_name: str = 'delta',
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract data for plotting (r, m) heatmap.
    """
    summary = results.get('summary_by_condition', {})
    
    if len(summary) == 0:
        print(f"Warning: No summary_by_condition found, building from individual_results")
        individual_results = results.get('individual_results', [])
        
        if len(individual_results) == 0:
            print("ERROR: No data found in results!")
            return np.array([]), np.array([]), np.array([[]])
        
        r_m_pairs = {}
        for result in individual_results:
            r = result.get('r_scale') or result.get('recurrent_scale', np.nan)
            m = result.get('missing_frac', np.nan)
            
            if np.isnan(r) or np.isnan(m):
                print(f"Warning: Missing r_scale or missing_frac in result: {list(result.keys())[:5]}")
                continue
            
            key = (r, m)
            if key not in r_m_pairs:
                r_m_pairs[key] = []
            
            metric_val = result.get(metric_name, np.nan)
            if not np.isnan(metric_val):
                r_m_pairs[key].append(metric_val)
        
        if len(r_m_pairs) == 0:
            print(f"ERROR: No valid (r, m) pairs found!")
            print(f"Sample result keys: {list(individual_results[0].keys()) if individual_results else 'N/A'}")
            return np.array([]), np.array([]), np.array([[]])
        
        r_values = sorted(set(r for r, m in r_m_pairs.keys()))
        m_values = sorted(set(m for r, m in r_m_pairs.keys()))
        
        print(f"Found {len(r_values)} r values: {r_values}")
        print(f"Found {len(m_values)} m values: {m_values}")
        
        metric_grid = np.full((len(r_values), len(m_values)), np.nan)
        
        for (r, m), values in r_m_pairs.items():
            r_idx = r_values.index(r)
            m_idx = m_values.index(m)
            metric_grid[r_idx, m_idx] = np.mean(values)
        
        return np.array(r_values), np.array(m_values), metric_grid
    
    r_values_set = set()
    m_values_set = set()
    
    for s in summary.values():
        r = s.get('r_scale') or s.get('recurrent_scale')
        m = s.get('missing_frac')
        if r is not None:
            r_values_set.add(r)
        if m is not None:
            m_values_set.add(m)
    
    r_values = sorted(r_values_set)
    m_values = sorted(m_values_set)
    
    metric_grid = np.full((len(r_values), len(m_values)), np.nan)
    
    for condition_key, condition_data in summary.items():
        r = condition_data.get('r_scale') or condition_data.get('recurrent_scale')
        m = condition_data.get('missing_frac')
        
        if r is None or m is None:
            continue
        
        r_idx = r_values.index(r)
        m_idx = m_values.index(m)
        
        metric_key = f'{metric_name}_mean'
        if metric_key in condition_data:
            metric_grid[r_idx, m_idx] = condition_data[metric_key]
    
    return np.array(r_values), np.array(m_values), metric_grid


# Example inference methods for testing

def naive_correlation_inference(spikes: np.ndarray, **kwargs) -> np.ndarray:
    """
    Naive correlation-based inference (baseline method).
    
    Args:
        spikes: [T, N] spike array
        **kwargs: Ignored
    
    Returns:
        W_inferred: [N, N] correlation-based connectivity estimate
    """
    # Compute spike count correlation
    N = spikes.shape[1]
    
    # Pearson correlation of spike trains
    W_inferred = np.corrcoef(spikes.T)
    
    # Remove self-connections
    np.fill_diagonal(W_inferred, 0)
    
    return W_inferred


def random_inference(spikes: np.ndarray, seed: int = 42, **kwargs) -> np.ndarray:
    """
    Random inference (null model baseline).
    
    Args:
        spikes: [T, N] spike array
        seed: Random seed
        **kwargs: Ignored
    
    Returns:
        W_inferred: [N, N] random connectivity
    """
    rng = np.random.default_rng(seed)
    N = spikes.shape[1]
    
    W_inferred = rng.standard_normal((N, N)) * 0.1
    np.fill_diagonal(W_inferred, 0)
    
    return W_inferred


def glm_inference_placeholder(spikes: np.ndarray, **kwargs) -> np.ndarray:
    """
    Placeholder for GLM-based inference.
    
    This is a simplified example. In practice, you would implement
    proper GLM fitting (e.g., using statsmodels or custom code).
    
    Args:
        spikes: [T, N] spike array
        **kwargs: Additional parameters (e.g., 'time_window', 'regularization')
    
    Returns:
        W_inferred: [N, N] GLM-estimated connectivity
    """
    T, N = spikes.shape
    
    # Simple implementation: for each neuron, fit linear regression
    # predicting its spike count from other neurons' recent activity
    
    time_window = kwargs.get('time_window', 10)  # Look back 10 time steps
    
    W_inferred = np.zeros((N, N))
    
    for post_idx in range(N):
        # Target: spike train of post-synaptic neuron
        y = spikes[time_window:, post_idx]
        
        # Features: recent activity of all other neurons
        X_list = []
        for pre_idx in range(N):
            if pre_idx == post_idx:
                continue
            # Sum spikes in recent time window
            recent_activity = np.convolve(
                spikes[:, pre_idx],
                np.ones(time_window),
                mode='valid'
            )
            X_list.append(recent_activity)
        
        if len(X_list) == 0:
            continue
        
        X = np.column_stack(X_list)
        
        # Simple linear regression (no regularization for now)
        try:
            from sklearn.linear_model import Ridge
            model = Ridge(alpha=kwargs.get('alpha', 1.0))
            model.fit(X, y)
            
            # Extract coefficients
            coef_idx = 0
            for pre_idx in range(N):
                if pre_idx != post_idx:
                    W_inferred[post_idx, pre_idx] = model.coef_[coef_idx]
                    coef_idx += 1
        except:
            # Fallback if sklearn not available
            pass
    
    return W_inferred