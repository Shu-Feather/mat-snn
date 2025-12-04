"""
Aggregation utilities for multi-trial metrics.
"""

import numpy as np
from typing import List, Dict, Optional, Callable
import warnings

from .weight_metrics import (
    compute_normalized_error,
    compute_bias_variance_decomposition,
    optimal_scale_factor,
)
from .detection_metrics import (
    compute_connection_detection_auc,
    compute_sign_accuracy,
)
from .structural_metrics import (
    compute_rank_correlation,
    compute_pearson_correlation,
)


class MetricsAggregator:
    """
    Aggregate metrics across multiple trials for a given (r, m) condition.
    """
    
    def __init__(
        self,
        W_true: np.ndarray,
        rescale: bool = True,
        exclude_diagonal: bool = True,
    ):
        """
        Args:
            W_true: Ground truth connectivity [N_obs, N_obs]
            rescale: Whether to rescale W_hat estimates
            exclude_diagonal: Whether to exclude diagonal in detection metrics
        """
        self.W_true = W_true
        self.rescale = rescale
        self.exclude_diagonal = exclude_diagonal
        
        self.W_hat_list = []
        self.trial_metrics = []
    
    def add_trial(self, W_hat: np.ndarray) -> Dict[str, float]:
        """
        Add a trial and compute its individual metrics.
        
        Args:
            W_hat: Inferred connectivity for this trial
        
        Returns:
            Dictionary of metrics for this trial
        """
        if W_hat.shape != self.W_true.shape:
            raise ValueError(
                f"Shape mismatch: W_hat {W_hat.shape} vs W_true {self.W_true.shape}"
            )
        
        self.W_hat_list.append(W_hat)
        
        # Compute individual metrics
        metrics = {}
        
        # Weight error
        weight_result = compute_normalized_error(
            self.W_true, W_hat, rescale=self.rescale
        )
        metrics['delta'] = weight_result['delta']
        metrics['alpha'] = weight_result['alpha']
        
        # Detection metrics
        auc_result = compute_connection_detection_auc(
            self.W_true, W_hat, exclude_diagonal=self.exclude_diagonal
        )
        metrics['roc_auc'] = auc_result['roc_auc']
        metrics['pr_auc'] = auc_result['pr_auc']
        
        # Sign accuracy
        sign_result = compute_sign_accuracy(
            self.W_true, W_hat, exclude_diagonal=self.exclude_diagonal
        )
        metrics['sign_accuracy'] = sign_result['sign_accuracy']
        
        # Correlations
        spearman_result = compute_rank_correlation(
            self.W_true, W_hat, exclude_diagonal=self.exclude_diagonal
        )
        metrics['spearman_rho'] = spearman_result['rho']
        
        pearson_result = compute_pearson_correlation(
            self.W_true, W_hat, exclude_diagonal=self.exclude_diagonal
        )
        metrics['pearson_r'] = pearson_result['r']
        
        self.trial_metrics.append(metrics)
        
        return metrics
    
    def compute_aggregated_metrics(self) -> Dict[str, float]:
        """
        Compute aggregated metrics across all trials.
        
        Returns:
            Dictionary containing:
                - Mean/std/median of individual trial metrics
                - Bias-variance decomposition
                - Bias angle
        """
        if len(self.W_hat_list) == 0:
            raise ValueError("No trials added yet")
        
        results = {}
        
        # Aggregate individual metrics
        for key in self.trial_metrics[0].keys():
            values = [m[key] for m in self.trial_metrics if not np.isnan(m[key])]
            
            if len(values) > 0:
                results[f'{key}_mean'] = np.mean(values)
                results[f'{key}_std'] = np.std(values)
                results[f'{key}_median'] = np.median(values)
                results[f'{key}_min'] = np.min(values)
                results[f'{key}_max'] = np.max(values)
            else:
                results[f'{key}_mean'] = np.nan
                results[f'{key}_std'] = np.nan
                results[f'{key}_median'] = np.nan
                results[f'{key}_min'] = np.nan
                results[f'{key}_max'] = np.nan
        
        # Bias-variance decomposition
        if len(self.W_hat_list) >= 2:
            bv_result = compute_bias_variance_decomposition(
                self.W_true, self.W_hat_list, rescale=self.rescale
            )
            
            results['delta_b'] = bv_result['delta_b']
            results['delta_v'] = bv_result['delta_v']
            results['delta_total'] = bv_result['delta_total']
            results['theta_b'] = bv_result['theta_b']
        else:
            results['delta_b'] = np.nan
            results['delta_v'] = np.nan
            results['delta_total'] = np.nan
            results['theta_b'] = np.nan
        
        # Number of trials
        results['n_trials'] = len(self.W_hat_list)
        
        return results
    
    def get_all_metrics(self) -> Dict[str, any]:
        """
        Get both individual trial metrics and aggregated metrics.
        
        Returns:
            Dictionary with:
                'trial_metrics': List of per-trial metrics
                'aggregated': Aggregated metrics
        """
        return {
            'trial_metrics': self.trial_metrics,
            'aggregated': self.compute_aggregated_metrics(),
        }


def aggregate_multiple_trials(
    W_true: np.ndarray,
    W_hat_list: List[np.ndarray],
    rescale: bool = True,
    exclude_diagonal: bool = True,
    neuron_types: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Convenience function to aggregate metrics from multiple trials.
    
    Args:
        W_true: Ground truth connectivity
        W_hat_list: List of inferred connectivity matrices
        rescale: Whether to rescale estimates
        exclude_diagonal: Whether to exclude diagonal
        neuron_types: Optional neuron type array for type-specific metrics
    
    Returns:
        Dictionary of aggregated metrics
    """
    aggregator = MetricsAggregator(
        W_true, rescale=rescale, exclude_diagonal=exclude_diagonal
    )
    
    for W_hat in W_hat_list:
        aggregator.add_trial(W_hat)
    
    results = aggregator.compute_aggregated_metrics()
    
    # Add type-specific metrics if neuron types provided
    if neuron_types is not None:
        from .detection_metrics import compute_ei_specific_sign_accuracy
        from .structural_metrics import compute_weight_correlation_by_type
        
        # Average over trials
        type_specific_sign = []
        type_specific_corr = []
        
        for W_hat in W_hat_list:
            sign_res = compute_ei_specific_sign_accuracy(
                W_true, W_hat, neuron_types, exclude_diagonal=exclude_diagonal
            )
            type_specific_sign.append(sign_res)
            
            corr_res = compute_weight_correlation_by_type(
                W_true, W_hat, neuron_types, exclude_diagonal=exclude_diagonal
            )
            type_specific_corr.append(corr_res)
        
        # Aggregate
        for key in type_specific_sign[0].keys():
            values = [d[key] for d in type_specific_sign if not np.isnan(d[key])]
            if len(values) > 0:
                results[f'{key}_mean'] = np.mean(values)
                results[f'{key}_std'] = np.std(values)
        
        for key in type_specific_corr[0].keys():
            values = [d[key] for d in type_specific_corr if not np.isnan(d[key])]
            if len(values) > 0:
                results[f'{key}_mean'] = np.mean(values)
                results[f'{key}_std'] = np.std(values)
    
    return results