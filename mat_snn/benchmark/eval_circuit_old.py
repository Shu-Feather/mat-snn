"""
Circuit inference evaluation interface.

This module provides a standard interface for evaluating
circuit inference algorithms on benchmark data.
"""

import numpy as np
from pathlib import Path
from typing import Dict, Callable, Optional, Tuple
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
import warnings


class CircuitInferenceEvaluator:
    """
    Evaluate circuit inference methods on benchmark data.
    """
    
    def __init__(self, sim_dir: str):
        """
        Args:
            sim_dir: Path to simulation directory
        """
        from .runner import load_simulation_data
        
        self.sim_dir = Path(sim_dir)
        self.data = load_simulation_data(sim_dir)
        
        # Extract key data
        self.spikes = self.data.get('spikes')  # [T, N]
        self.W_true = self.data.get('W')  # [N, N]
        self.mask = self.data['mask']  # [N] bool array
        self.N = len(self.mask)
        self.N_observed = self.mask.sum()
        
        # Get observed data
        if self.spikes is not None:
            self.spikes_observed = self.spikes[:, self.mask]
        else:
            self.spikes_observed = None
        
        if self.W_true is not None:
            # Ground truth for observed-to-observed connections
            self.W_true_observed = self.W_true[np.ix_(self.mask, self.mask)]
        else:
            self.W_true_observed = None
    
    def evaluate_method(
        self,
        inference_fn: Callable,
        inference_kwargs: Optional[Dict] = None,
    ) -> Dict[str, float]:
        """
        Evaluate a circuit inference method.
        
        Args:
            inference_fn: Function that takes spikes and returns W_inferred
                         Signature: fn(spikes, **kwargs) -> W_inferred [N_obs, N_obs]
            inference_kwargs: Additional kwargs for inference_fn
        
        Returns:
            Dictionary of evaluation metrics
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
        
        # Compute metrics
        metrics = self._compute_metrics(W_inferred, self.W_true_observed)
        
        return metrics
    
    def _compute_metrics(
        self,
        W_inferred: np.ndarray,
        W_true: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute evaluation metrics.
        
        Args:
            W_inferred: Inferred connectivity [N_obs, N_obs]
            W_true: Ground truth connectivity [N_obs, N_obs]
        
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Flatten and remove self-connections
        N = W_true.shape[0]
        mask_off_diag = ~np.eye(N, dtype=bool)
        
        W_true_flat = W_true[mask_off_diag]
        W_inferred_flat = W_inferred[mask_off_diag]
        
        # Binary connection detection (any connection vs no connection)
        y_true_binary = (W_true_flat != 0).astype(int)
        y_score = np.abs(W_inferred_flat)  # Use magnitude for prediction
        
        if len(np.unique(y_true_binary)) > 1:
            # AUROC
            try:
                metrics['auroc'] = roc_auc_score(y_true_binary, y_score)
            except Exception as e:
                warnings.warn(f"Could not compute AUROC: {e}")
                metrics['auroc'] = np.nan
            
            # Average Precision
            try:
                metrics['average_precision'] = average_precision_score(
                    y_true_binary, y_score
                )
            except Exception as e:
                warnings.warn(f"Could not compute AP: {e}")
                metrics['average_precision'] = np.nan
        else:
            metrics['auroc'] = np.nan
            metrics['average_precision'] = np.nan
        
        # Sign accuracy (for detected connections)
        detected_mask = y_true_binary == 1
        if detected_mask.sum() > 0:
            sign_true = np.sign(W_true_flat[detected_mask])
            sign_inferred = np.sign(W_inferred_flat[detected_mask])
            metrics['sign_accuracy'] = (sign_true == sign_inferred).mean()
        else:
            metrics['sign_accuracy'] = np.nan
        
        # Weight correlation (for non-zero connections)
        if detected_mask.sum() > 0:
            corr = np.corrcoef(
                W_true_flat[detected_mask],
                W_inferred_flat[detected_mask]
            )[0, 1]
            metrics['weight_correlation'] = corr
        else:
            metrics['weight_correlation'] = np.nan
        
        # MSE
        metrics['mse'] = np.mean((W_true_flat - W_inferred_flat) ** 2)
        
        # MAE
        metrics['mae'] = np.mean(np.abs(W_true_flat - W_inferred_flat))
        
        # Normalized MSE
        var_true = np.var(W_true_flat)
        metrics['nmse'] = metrics['mse'] / var_true if var_true > 0 else np.nan
        
        # Sparsity metrics
        sparsity_true = (y_true_binary == 0).mean()
        
        # Threshold inferred weights to get binary prediction
        threshold = np.percentile(y_score, sparsity_true * 100)
        y_pred_binary = (y_score >= threshold).astype(int)
        
        # Precision, Recall, F1
        from sklearn.metrics import precision_score, recall_score, f1_score
        
        try:
            metrics['precision'] = precision_score(
                y_true_binary, y_pred_binary, zero_division=0
            )
            metrics['recall'] = recall_score(
                y_true_binary, y_pred_binary, zero_division=0
            )
            metrics['f1_score'] = f1_score(
                y_true_binary, y_pred_binary, zero_division=0
            )
        except Exception as e:
            warnings.warn(f"Could not compute precision/recall: {e}")
            metrics['precision'] = np.nan
            metrics['recall'] = np.nan
            metrics['f1_score'] = np.nan
        
        return metrics


def evaluate_on_benchmark(
    benchmark_dir: str,
    inference_fn: Callable,
    inference_kwargs: Optional[Dict] = None,
    filter_fn: Optional[Callable[[Dict], bool]] = None,
    verbose: bool = True,
) -> Dict:
    """
    Evaluate inference method on entire benchmark.
    
    Args:
        benchmark_dir: Path to benchmark results directory
        inference_fn: Inference function
        inference_kwargs: Kwargs for inference function
        filter_fn: Optional function to filter which simulations to evaluate
                   Signature: fn(metadata) -> bool
        verbose: Print progress
    
    Returns:
        Dictionary with aggregated results
    """
    from .runner import load_benchmark_results
    from tqdm import tqdm
    
    # Load benchmark summary
    summary = load_benchmark_results(benchmark_dir)
    results_list = summary['results']
    
    # Filter results if requested
    if filter_fn is not None:
        results_list = [r for r in results_list if filter_fn(r)]
    
    if verbose:
        print(f"Evaluating on {len(results_list)} simulations...")
    
    # Evaluate each simulation
    all_metrics = []
    
    iterator = tqdm(results_list) if verbose else results_list
    
    for result in iterator:
        sim_dir = Path(benchmark_dir) / result['dir_name']
        
        try:
            evaluator = CircuitInferenceEvaluator(str(sim_dir))
            metrics = evaluator.evaluate_method(inference_fn, inference_kwargs)
            
            # Add metadata
            metrics_with_meta = {
                **result,
                **metrics,
            }
            all_metrics.append(metrics_with_meta)
            
        except Exception as e:
            if verbose:
                print(f"\nError evaluating {result['dir_name']}: {e}")
            continue
    
    # Aggregate results
    aggregated = aggregate_metrics(all_metrics)
    
    return {
        'individual_results': all_metrics,
        'aggregated': aggregated,
    }


def aggregate_metrics(metrics_list: list) -> Dict:
    """
    Aggregate metrics across simulations.
    
    Args:
        metrics_list: List of metric dictionaries
    
    Returns:
        Dictionary with mean and std for each metric
    """
    if len(metrics_list) == 0:
        return {}
    
    # Identify metric keys (exclude metadata)
    metadata_keys = {
        'dir_name', 'recurrent_scale', 'missing_frac', 'rep',
        'r_E', 'r_I', 'N_e', 'N_i', 'N_observed', 'seed',
        'n_connections', 'mean_rate_exc', 'std_rate_exc',
        'mean_rate_inh', 'std_rate_inh', 'mean_lv_exc',
        'std_lv_exc', 'mean_lv_inh', 'std_lv_inh'
    }
    
    metric_keys = set(metrics_list[0].keys()) - metadata_keys
    
    aggregated = {}
    
    for key in metric_keys:
        values = [m[key] for m in metrics_list if key in m and not np.isnan(m[key])]
        
        if len(values) > 0:
            aggregated[f'{key}_mean'] = np.mean(values)
            aggregated[f'{key}_std'] = np.std(values)
            aggregated[f'{key}_median'] = np.median(values)
            aggregated[f'{key}_n'] = len(values)
        else:
            aggregated[f'{key}_mean'] = np.nan
            aggregated[f'{key}_std'] = np.nan
            aggregated[f'{key}_median'] = np.nan
            aggregated[f'{key}_n'] = 0
    
    return aggregated


# Example inference methods for testing

def naive_correlation_inference(spikes: np.ndarray, **kwargs) -> np.ndarray:
    """
    Naive correlation-based inference (for testing).
    
    Args:
        spikes: [T, N] spike array
    
    Returns:
        W_inferred: [N, N] inferred connectivity
    """
    # Compute spike count correlation
    N = spikes.shape[1]
    W_inferred = np.corrcoef(spikes.T)
    
    # Remove self-connections
    np.fill_diagonal(W_inferred, 0)
    
    return W_inferred


def random_inference(spikes: np.ndarray, seed: int = 42, **kwargs) -> np.ndarray:
    """
    Random inference (baseline).
    
    Args:
        spikes: [T, N] spike array
        seed: Random seed
    
    Returns:
        W_inferred: [N, N] random connectivity
    """
    np.random.seed(seed)
    N = spikes.shape[1]
    W_inferred = np.random.randn(N, N) * 0.1
    np.fill_diagonal(W_inferred, 0)
    return W_inferred