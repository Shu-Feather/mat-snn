"""
Connection detection metrics: AUC, sign accuracy.
"""

import numpy as np
from typing import Optional, Dict, Tuple
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)
import warnings


def compute_connection_detection_auc(
    W_true: np.ndarray,
    W_hat: np.ndarray,
    exclude_diagonal: bool = True,
    score_type: str = 'absolute',
) -> Dict[str, float]:
    """
    Compute AUC for binary connection detection.
    
    Binary labels: A_ij = 1 if |W_true[i,j]| > 0, else 0
    Scores: |W_hat[i,j]| (or other options)
    
    Args:
        W_true: Ground truth connectivity [N_obs, N_obs]
        W_hat: Inferred connectivity [N_obs, N_obs]
        exclude_diagonal: If True, exclude self-connections
        score_type: How to compute scores from W_hat:
            'absolute': |W_hat[i,j]|
            'raw': W_hat[i,j]
            'squared': W_hat[i,j]^2
    
    Returns:
        Dictionary containing:
            'roc_auc': ROC-AUC score
            'pr_auc': Precision-Recall AUC
            'n_positive': Number of true connections
            'n_negative': Number of true non-connections
            'sparsity': Fraction of zero connections
    """
    if W_hat.shape != W_true.shape:
        raise ValueError(f"Shape mismatch: {W_true.shape} vs {W_hat.shape}")
    
    N = W_true.shape[0]
    
    # Create mask for off-diagonal elements
    if exclude_diagonal:
        mask = ~np.eye(N, dtype=bool)
    else:
        mask = np.ones((N, N), dtype=bool)
    
    # Flatten and apply mask
    W_true_flat = W_true[mask]
    W_hat_flat = W_hat[mask]
    
    # Binary labels (connection exists or not)
    y_true = (np.abs(W_true_flat) > 1e-12).astype(int)
    
    # Compute scores
    if score_type == 'absolute':
        y_score = np.abs(W_hat_flat)
    elif score_type == 'raw':
        y_score = W_hat_flat
    elif score_type == 'squared':
        y_score = W_hat_flat ** 2
    else:
        raise ValueError(f"Unknown score_type: {score_type}")
    
    # Count positives and negatives
    n_positive = np.sum(y_true)
    n_negative = np.sum(1 - y_true)
    sparsity = n_negative / len(y_true)
    
    # Check if we have both classes
    if n_positive == 0 or n_negative == 0:
        warnings.warn(
            f"Only one class present (n_pos={n_positive}, n_neg={n_negative}). "
            "Cannot compute AUC."
        )
        return {
            'roc_auc': np.nan,
            'pr_auc': np.nan,
            'n_positive': int(n_positive),
            'n_negative': int(n_negative),
            'sparsity': sparsity,
        }
    
    # Compute ROC-AUC
    try:
        roc_auc = roc_auc_score(y_true, y_score)
    except Exception as e:
        warnings.warn(f"Failed to compute ROC-AUC: {e}")
        roc_auc = np.nan
    
    # Compute PR-AUC (more informative for sparse networks)
    try:
        pr_auc = average_precision_score(y_true, y_score)
    except Exception as e:
        warnings.warn(f"Failed to compute PR-AUC: {e}")
        pr_auc = np.nan
    
    return {
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'n_positive': int(n_positive),
        'n_negative': int(n_negative),
        'sparsity': sparsity,
    }


def compute_sign_accuracy(
    W_true: np.ndarray,
    W_hat: np.ndarray,
    exclude_diagonal: bool = True,
    connection_threshold: float = 1e-12,
) -> Dict[str, float]:
    """
    Compute sign accuracy for detected connections (E/I classification).
    
    Only considers edges where |W_true[i,j]| > threshold.
    
    Args:
        W_true: Ground truth connectivity [N_obs, N_obs]
        W_hat: Inferred connectivity [N_obs, N_obs]
        exclude_diagonal: If True, exclude self-connections
        connection_threshold: Minimum |W_true[i,j]| to consider as connection
    
    Returns:
        Dictionary containing:
            'sign_accuracy': Overall sign accuracy on true connections
            'sign_accuracy_exc': Sign accuracy on excitatory connections
            'sign_accuracy_inh': Sign accuracy on inhibitory connections
            'n_connections': Total number of true connections
            'n_exc': Number of excitatory connections
            'n_inh': Number of inhibitory connections
            'n_sign_correct': Number of correctly identified signs
    """
    if W_hat.shape != W_true.shape:
        raise ValueError(f"Shape mismatch: {W_true.shape} vs {W_hat.shape}")
    
    N = W_true.shape[0]
    
    # Create mask for off-diagonal elements
    if exclude_diagonal:
        mask = ~np.eye(N, dtype=bool)
    else:
        mask = np.ones((N, N), dtype=bool)
    
    # Flatten
    W_true_flat = W_true[mask]
    W_hat_flat = W_hat[mask]
    
    # Find true connections
    connection_mask = (np.abs(W_true_flat) > connection_threshold)
    
    if connection_mask.sum() == 0:
        warnings.warn("No connections found in W_true")
        return {
            'sign_accuracy': np.nan,
            'sign_accuracy_exc': np.nan,
            'sign_accuracy_inh': np.nan,
            'n_connections': 0,
            'n_exc': 0,
            'n_inh': 0,
            'n_sign_correct': 0,
        }
    
    # Extract connected edges
    W_true_conn = W_true_flat[connection_mask]
    W_hat_conn = W_hat_flat[connection_mask]
    
    # Compute signs
    sign_true = np.sign(W_true_conn)
    sign_hat = np.sign(W_hat_conn)
    
    # Overall sign accuracy
    sign_correct = (sign_true == sign_hat)
    sign_accuracy = sign_correct.mean()
    
    # Separate by excitatory/inhibitory
    exc_mask = (sign_true > 0)
    inh_mask = (sign_true < 0)
    
    n_exc = exc_mask.sum()
    n_inh = inh_mask.sum()
    
    if n_exc > 0:
        sign_accuracy_exc = sign_correct[exc_mask].mean()
    else:
        sign_accuracy_exc = np.nan
    
    if n_inh > 0:
        sign_accuracy_inh = sign_correct[inh_mask].mean()
    else:
        sign_accuracy_inh = np.nan
    
    return {
        'sign_accuracy': sign_accuracy,
        'sign_accuracy_exc': sign_accuracy_exc,
        'sign_accuracy_inh': sign_accuracy_inh,
        'n_connections': int(connection_mask.sum()),
        'n_exc': int(n_exc),
        'n_inh': int(n_inh),
        'n_sign_correct': int(sign_correct.sum()),
    }


def compute_ei_specific_sign_accuracy(
    W_true: np.ndarray,
    W_hat: np.ndarray,
    neuron_types: np.ndarray,
    exclude_diagonal: bool = True,
) -> Dict[str, float]:
    """
    Compute sign accuracy broken down by connection type (E→E, E→I, I→E, I→I).
    
    Args:
        W_true: Ground truth connectivity [N_obs, N_obs]
        W_hat: Inferred connectivity [N_obs, N_obs]
        neuron_types: [N_obs] array, 1 for excitatory, 0 for inhibitory
        exclude_diagonal: If True, exclude self-connections
    
    Returns:
        Dictionary with sign accuracy for each connection type
    """
    if W_hat.shape != W_true.shape:
        raise ValueError(f"Shape mismatch: {W_true.shape} vs {W_hat.shape}")
    
    if len(neuron_types) != W_true.shape[0]:
        raise ValueError(
            f"neuron_types length {len(neuron_types)} != matrix size {W_true.shape[0]}"
        )
    
    N = W_true.shape[0]
    
    # Create connection type masks
    is_exc = neuron_types.astype(bool)
    
    # Create masks for each connection type
    # E→E: pre excitatory, post excitatory
    mask_EE = np.outer(is_exc, is_exc)
    # E→I: pre excitatory, post inhibitory
    mask_EI = np.outer(~is_exc, is_exc)
    # I→E: pre inhibitory, post excitatory
    mask_IE = np.outer(is_exc, ~is_exc)
    # I→I: pre inhibitory, post inhibitory
    mask_II = np.outer(~is_exc, ~is_exc)
    
    # Exclude diagonal if requested
    if exclude_diagonal:
        diag_mask = np.eye(N, dtype=bool)
        mask_EE = mask_EE & ~diag_mask
        mask_EI = mask_EI & ~diag_mask
        mask_IE = mask_IE & ~diag_mask
        mask_II = mask_II & ~diag_mask
    
    results = {}
    
    # Compute sign accuracy for each type
    for conn_type, mask in [('EE', mask_EE), ('EI', mask_EI), 
                             ('IE', mask_IE), ('II', mask_II)]:
        W_true_type = W_true[mask]
        W_hat_type = W_hat[mask]
        
        # Find connections
        connection_mask = (np.abs(W_true_type) > 1e-12)
        n_conn = connection_mask.sum()
        
        if n_conn == 0:
            results[f'sign_acc_{conn_type}'] = np.nan
            results[f'n_conn_{conn_type}'] = 0
            continue
        
        # Extract connected edges
        W_true_conn = W_true_type[connection_mask]
        W_hat_conn = W_hat_type[connection_mask]
        
        # Compute signs
        sign_true = np.sign(W_true_conn)
        sign_hat = np.sign(W_hat_conn)
        
        # Accuracy
        sign_correct = (sign_true == sign_hat)
        sign_accuracy = sign_correct.mean()
        
        results[f'sign_acc_{conn_type}'] = sign_accuracy
        results[f'n_conn_{conn_type}'] = int(n_conn)
    
    return results


def compute_precision_recall_at_sparsity(
    W_true: np.ndarray,
    W_hat: np.ndarray,
    exclude_diagonal: bool = True,
) -> Dict[str, float]:
    """
    Compute precision/recall when thresholding W_hat at true sparsity level.
    
    This gives a single operating point: threshold W_hat to match the
    sparsity of W_true, then compute precision and recall.
    
    Args:
        W_true: Ground truth connectivity [N_obs, N_obs]
        W_hat: Inferred connectivity [N_obs, N_obs]
        exclude_diagonal: If True, exclude self-connections
    
    Returns:
        Dictionary with precision, recall, F1 score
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
    W_true_flat = W_true[mask]
    W_hat_flat = W_hat[mask]
    
    # Binary labels
    y_true = (np.abs(W_true_flat) > 1e-12).astype(int)
    
    # Compute score and threshold
    y_score = np.abs(W_hat_flat)
    
    # True sparsity (fraction of zeros)
    sparsity = (y_true == 0).mean()
    
    # Threshold at this percentile
    threshold = np.percentile(y_score, sparsity * 100)
    
    # Predicted labels
    y_pred = (y_score >= threshold).astype(int)
    
    # Compute metrics
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    
    # Precision and recall
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    # F1 score
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    
    # Accuracy
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    
    return {
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'accuracy': accuracy,
        'threshold': threshold,
        'sparsity': sparsity,
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'tn': int(tn),
    }