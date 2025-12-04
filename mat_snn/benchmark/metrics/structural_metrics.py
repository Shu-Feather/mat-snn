"""
Structural metrics: rank correlation, Pearson correlation, etc.
"""

import numpy as np
from typing import Dict
from scipy import stats
import warnings


def compute_rank_correlation(
    W_true: np.ndarray,
    W_hat: np.ndarray,
    exclude_diagonal: bool = True,
    method: str = 'spearman',
) -> Dict[str, float]:
    """
    Compute rank correlation between W_true and W_hat.
    
    This measures whether the ranking of connection strengths is preserved.
    
    Args:
        W_true: Ground truth connectivity [N_obs, N_obs]
        W_hat: Inferred connectivity [N_obs, N_obs]
        exclude_diagonal: If True, exclude self-connections
        method: 'spearman' or 'kendall'
    
    Returns:
        Dictionary containing:
            'rho': Correlation coefficient
            'pvalue': P-value
            'method': Method used
    """
    if W_hat.shape != W_true.shape:
        raise ValueError(f"Shape mismatch: {W_true.shape} vs {W_hat.shape}")
    
    N = W_true.shape[0]
    
    # Create mask
    if exclude_diagonal:
        mask = ~np.eye(N, dtype=bool)
    else:
        mask = np.ones((N, N), dtype=bool)
    
    # Flatten
    w_true = W_true[mask].flatten()
    w_hat = W_hat[mask].flatten()
    
    # Compute correlation
    if method == 'spearman':
        rho, pvalue = stats.spearmanr(w_true, w_hat)
    elif method == 'kendall':
        rho, pvalue = stats.kendalltau(w_true, w_hat)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return {
        'rho': rho,
        'pvalue': pvalue,
        'method': method,
    }


def compute_pearson_correlation(
    W_true: np.ndarray,
    W_hat: np.ndarray,
    exclude_diagonal: bool = True,
) -> Dict[str, float]:
    """
    Compute Pearson correlation between W_true and W_hat.
    
    Args:
        W_true: Ground truth connectivity [N_obs, N_obs]
        W_hat: Inferred connectivity [N_obs, N_obs]
        exclude_diagonal: If True, exclude self-connections
    
    Returns:
        Dictionary containing:
            'r': Pearson correlation coefficient
            'pvalue': P-value
            'r_squared': Coefficient of determination
    """
    if W_hat.shape != W_true.shape:
        raise ValueError(f"Shape mismatch: {W_true.shape} vs {W_hat.shape}")
    
    N = W_true.shape[0]
    
    # Create mask
    if exclude_diagonal:
        mask = ~np.eye(N, dtype=bool)
    else:
        mask = np.ones((N, N), dtype=bool)
    
    # Flatten
    w_true = W_true[mask].flatten()
    w_hat = W_hat[mask].flatten()
    
    # Compute Pearson correlation
    r, pvalue = stats.pearsonr(w_true, w_hat)
    
    return {
        'r': r,
        'pvalue': pvalue,
        'r_squared': r ** 2,
    }


def compute_weight_correlation_by_type(
    W_true: np.ndarray,
    W_hat: np.ndarray,
    neuron_types: np.ndarray,
    exclude_diagonal: bool = True,
) -> Dict[str, float]:
    """
    Compute weight correlation separately for each connection type.
    
    Args:
        W_true: Ground truth connectivity [N_obs, N_obs]
        W_hat: Inferred connectivity [N_obs, N_obs]
        neuron_types: [N_obs] array, 1 for excitatory, 0 for inhibitory
        exclude_diagonal: If True, exclude self-connections
    
    Returns:
        Dictionary with correlations for each connection type
    """
    if W_hat.shape != W_true.shape:
        raise ValueError(f"Shape mismatch: {W_true.shape} vs {W_hat.shape}")
    
    if len(neuron_types) != W_true.shape[0]:
        raise ValueError(
            f"neuron_types length {len(neuron_types)} != matrix size {W_true.shape[0]}"
        )
    
    N = W_true.shape[0]
    is_exc = neuron_types.astype(bool)
    
    # Create connection type masks
    mask_EE = np.outer(is_exc, is_exc)
    mask_EI = np.outer(~is_exc, is_exc)
    mask_IE = np.outer(is_exc, ~is_exc)
    mask_II = np.outer(~is_exc, ~is_exc)
    
    if exclude_diagonal:
        diag_mask = np.eye(N, dtype=bool)
        mask_EE = mask_EE & ~diag_mask
        mask_EI = mask_EI & ~diag_mask
        mask_IE = mask_IE & ~diag_mask
        mask_II = mask_II & ~diag_mask
    
    results = {}
    
    for conn_type, mask in [('EE', mask_EE), ('EI', mask_EI), 
                             ('IE', mask_IE), ('II', mask_II)]:
        w_true = W_true[mask].flatten()
        w_hat = W_hat[mask].flatten()
        
        if len(w_true) < 2:
            results[f'pearson_r_{conn_type}'] = np.nan
            results[f'spearman_rho_{conn_type}'] = np.nan
            continue
        
        # Pearson
        try:
            r, _ = stats.pearsonr(w_true, w_hat)
            results[f'pearson_r_{conn_type}'] = r
        except:
            results[f'pearson_r_{conn_type}'] = np.nan
        
        # Spearman
        try:
            rho, _ = stats.spearmanr(w_true, w_hat)
            results[f'spearman_rho_{conn_type}'] = rho
        except:
            results[f'spearman_rho_{conn_type}'] = np.nan
    
    return results


def compute_top_k_overlap(
    W_true: np.ndarray,
    W_hat: np.ndarray,
    k: int = 100,
    exclude_diagonal: bool = True,
) -> Dict[str, float]:
    """
    Compute overlap in top-k strongest connections.
    
    This measures: among the k strongest connections in W_true,
    how many are also in the top-k of W_hat?
    
    Args:
        W_true: Ground truth connectivity [N_obs, N_obs]
        W_hat: Inferred connectivity [N_obs, N_obs]
        k: Number of top connections to consider
        exclude_diagonal: If True, exclude self-connections
    
    Returns:
        Dictionary containing:
            'overlap': Fraction of top-k that overlap
            'jaccard': Jaccard index of top-k sets
            'k': Value of k used
    """
    if W_hat.shape != W_true.shape:
        raise ValueError(f"Shape mismatch: {W_true.shape} vs {W_hat.shape}")
    
    N = W_true.shape[0]
    
    # Create mask
    if exclude_diagonal:
        mask = ~np.eye(N, dtype=bool)
    else:
        mask = np.ones((N, N), dtype=bool)
    
    # Get indices in flattened array
    n_elements = mask.sum()
    k = min(k, n_elements)  # Cap k at available elements
    
    # Flatten and get absolute values
    w_true_abs = np.abs(W_true[mask])
    w_hat_abs = np.abs(W_hat[mask])
    
    # Get top-k indices
    top_k_true = set(np.argsort(w_true_abs)[-k:])
    top_k_hat = set(np.argsort(w_hat_abs)[-k:])
    
    # Compute overlap
    intersection = top_k_true & top_k_hat
    union = top_k_true | top_k_hat
    
    overlap = len(intersection) / k
    jaccard = len(intersection) / len(union) if len(union) > 0 else 0.0
    
    return {
        'overlap': overlap,
        'jaccard': jaccard,
        'k': k,
        'n_overlap': len(intersection),
    }