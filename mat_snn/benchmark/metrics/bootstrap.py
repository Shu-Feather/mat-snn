"""
Bootstrap confidence intervals for metrics.
"""

import numpy as np
from typing import Dict, List, Callable, Optional, Tuple
from tqdm import tqdm
import warnings


def bootstrap_metric(
    W_true: np.ndarray,
    W_hat_list: List[np.ndarray],
    metric_fn: Callable,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: Optional[int] = None,
    verbose: bool = False,
) -> Dict[str, float]:
    """
    Compute bootstrap confidence intervals for a metric.
    
    Args:
        W_true: Ground truth connectivity [N, N]
        W_hat_list: List of K inferred connectivity matrices
        metric_fn: Function that takes (W_true, W_hat) and returns float
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level (e.g., 0.95 for 95% CI)
        seed: Random seed
        verbose: Show progress bar
    
    Returns:
        Dictionary with:
            'mean': Bootstrap mean
            'std': Bootstrap standard error
            'ci_lower': Lower confidence bound
            'ci_upper': Upper confidence bound
            'median': Bootstrap median
    """
    if len(W_hat_list) == 0:
        raise ValueError("W_hat_list is empty")
    
    K = len(W_hat_list)
    rng = np.random.default_rng(seed)
    
    # Bootstrap samples
    bootstrap_values = []
    
    iterator = tqdm(range(n_bootstrap), desc="Bootstrap") if verbose else range(n_bootstrap)
    
    for _ in iterator:
        # Resample with replacement
        indices = rng.choice(K, size=K, replace=True)
        W_hat_sample = [W_hat_list[i] for i in indices]
        
        # Compute metric on bootstrap sample
        # For metrics that need multiple trials, average over sample
        if len(W_hat_sample) == 1:
            metric_val = metric_fn(W_true, W_hat_sample[0])
        else:
            # If metric function expects single W_hat, average metric over samples
            metric_vals = [metric_fn(W_true, W_hat) for W_hat in W_hat_sample]
            metric_val = np.mean(metric_vals)
        
        bootstrap_values.append(metric_val)
    
    bootstrap_values = np.array(bootstrap_values)
    
    # Remove NaN values
    bootstrap_values = bootstrap_values[~np.isnan(bootstrap_values)]
    
    if len(bootstrap_values) == 0:
        warnings.warn("All bootstrap samples resulted in NaN")
        return {
            'mean': np.nan,
            'std': np.nan,
            'ci_lower': np.nan,
            'ci_upper': np.nan,
            'median': np.nan,
        }
    
    # Compute statistics
    alpha = 1 - confidence_level
    percentiles = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    ci_lower, ci_upper = np.percentile(bootstrap_values, percentiles)
    
    return {
        'mean': np.mean(bootstrap_values),
        'std': np.std(bootstrap_values),
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'median': np.median(bootstrap_values),
        'n_bootstrap': len(bootstrap_values),
    }


def bootstrap_all_metrics(
    W_true: np.ndarray,
    W_hat_list: List[np.ndarray],
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: Optional[int] = None,
    verbose: bool = False,
) -> Dict[str, Dict[str, float]]:
    """
    Compute bootstrap CIs for all standard metrics.
    
    Args:
        W_true: Ground truth connectivity
        W_hat_list: List of inferred connectivity matrices
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level
        seed: Random seed
        verbose: Show progress
    
    Returns:
        Dictionary mapping metric name to bootstrap statistics
    """
    from .weight_metrics import compute_normalized_error
    from .detection_metrics import compute_connection_detection_auc, compute_sign_accuracy
    from .structural_metrics import compute_rank_correlation
    
    metrics_to_bootstrap = {
        'delta': lambda W_t, W_h: compute_normalized_error(W_t, W_h, rescale=True)['delta'],
        'roc_auc': lambda W_t, W_h: compute_connection_detection_auc(W_t, W_h)['roc_auc'],
        'sign_accuracy': lambda W_t, W_h: compute_sign_accuracy(W_t, W_h)['sign_accuracy'],
        'spearman_rho': lambda W_t, W_h: compute_rank_correlation(W_t, W_h)['rho'],
    }
    
    results = {}
    
    for metric_name, metric_fn in metrics_to_bootstrap.items():
        if verbose:
            print(f"Bootstrapping {metric_name}...")
        
        bs_result = bootstrap_metric(
            W_true, W_hat_list, metric_fn,
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            seed=seed,
            verbose=False,
        )
        
        results[metric_name] = bs_result
    
    return results


def permutation_test(
    W_true: np.ndarray,
    W_hat_list_A: List[np.ndarray],
    W_hat_list_B: List[np.ndarray],
    metric_fn: Callable,
    n_permutations: int = 10000,
    seed: Optional[int] = None,
    verbose: bool = False,
) -> Dict[str, float]:
    """
    Permutation test to compare two methods.
    
    Null hypothesis: Methods A and B have the same performance.
    
    Args:
        W_true: Ground truth connectivity
        W_hat_list_A: Inferences from method A
        W_hat_list_B: Inferences from method B
        metric_fn: Function that takes (W_true, W_hat) and returns float
        n_permutations: Number of permutations
        seed: Random seed
        verbose: Show progress
    
    Returns:
        Dictionary with:
            'observed_diff': Observed difference (mean_A - mean_B)
            'pvalue': Two-sided p-value
            'pvalue_greater': P(A > B) under null
            'pvalue_less': P(A < B) under null
    """
    if len(W_hat_list_A) == 0 or len(W_hat_list_B) == 0:
        raise ValueError("Empty inference lists")
    
    rng = np.random.default_rng(seed)
    
    # Compute observed metrics
    metrics_A = [metric_fn(W_true, W_hat) for W_hat in W_hat_list_A]
    metrics_B = [metric_fn(W_true, W_hat) for W_hat in W_hat_list_B]
    
    observed_mean_A = np.nanmean(metrics_A)
    observed_mean_B = np.nanmean(metrics_B)
    observed_diff = observed_mean_A - observed_mean_B
    
    # Combine all inferences
    all_inferences = W_hat_list_A + W_hat_list_B
    all_metrics = metrics_A + metrics_B
    
    n_A = len(W_hat_list_A)
    n_B = len(W_hat_list_B)
    n_total = n_A + n_B
    
    # Permutation distribution
    perm_diffs = []
    
    iterator = tqdm(range(n_permutations), desc="Permutation test") if verbose else range(n_permutations)
    
    for _ in iterator:
        # Randomly shuffle assignments
        perm_indices = rng.permutation(n_total)
        perm_A_indices = perm_indices[:n_A]
        perm_B_indices = perm_indices[n_A:]
        
        perm_metrics_A = [all_metrics[i] for i in perm_A_indices]
        perm_metrics_B = [all_metrics[i] for i in perm_B_indices]
        
        perm_mean_A = np.nanmean(perm_metrics_A)
        perm_mean_B = np.nanmean(perm_metrics_B)
        perm_diff = perm_mean_A - perm_mean_B
        
        perm_diffs.append(perm_diff)
    
    perm_diffs = np.array(perm_diffs)
    
    # Compute p-values
    pvalue_greater = np.mean(perm_diffs >= observed_diff)
    pvalue_less = np.mean(perm_diffs <= observed_diff)
    pvalue_twosided = 2 * min(pvalue_greater, pvalue_less)
    
    return {
        'observed_diff': observed_diff,
        'observed_mean_A': observed_mean_A,
        'observed_mean_B': observed_mean_B,
        'pvalue': pvalue_twosided,
        'pvalue_greater': pvalue_greater,
        'pvalue_less': pvalue_less,
        'n_permutations': n_permutations,
    }