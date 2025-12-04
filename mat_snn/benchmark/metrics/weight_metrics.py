"""
Weight-based metrics: Δ, Δ_b, Δ_v, θ_b

All metrics operate on the observed submatrix W[O, O].
"""

import numpy as np
from typing import Optional, Dict, List
import warnings


def optimal_scale_factor(W_true: np.ndarray, W_hat: np.ndarray) -> float:
    """
    Compute optimal scalar to align W_hat to W_true.
    
    α* = argmin_α ||W_true - α W_hat||_F^2
       = <W_true, W_hat> / ||W_hat||_F^2
    
    Args:
        W_true: Ground truth connectivity [N_obs, N_obs]
        W_hat: Inferred connectivity [N_obs, N_obs]
    
    Returns:
        alpha_star: Optimal scaling factor
    """
    if W_hat.shape != W_true.shape:
        raise ValueError(
            f"Shape mismatch: W_true {W_true.shape} vs W_hat {W_hat.shape}"
        )
    
    # Flatten matrices
    w_true_flat = W_true.flatten()
    w_hat_flat = W_hat.flatten()
    
    # Compute inner product and norm
    numerator = np.dot(w_true_flat, w_hat_flat)
    denominator = np.dot(w_hat_flat, w_hat_flat)
    
    if denominator < 1e-12:
        warnings.warn("W_hat is nearly zero, returning alpha=1.0")
        return 1.0
    
    alpha_star = numerator / denominator
    
    return alpha_star


def compute_normalized_error(
    W_true: np.ndarray,
    W_hat: np.ndarray,
    rescale: bool = True,
) -> Dict[str, float]:
    """
    Compute normalized Frobenius error Δ(r,m).
    
    Δ(r,m) = ||W_true - α* W_hat||_F / ||W_true||_F
    
    Args:
        W_true: Ground truth connectivity [N_obs, N_obs]
        W_hat: Inferred connectivity [N_obs, N_obs]
        rescale: If True, compute optimal α and use W_tilde = α* W_hat
    
    Returns:
        Dictionary containing:
            'delta': Normalized error Δ
            'alpha': Scaling factor used (1.0 if rescale=False)
            'error_raw': Unnormalized error ||W_true - W_tilde||_F
            'norm_true': Normalization factor ||W_true||_F
    """
    if W_hat.shape != W_true.shape:
        raise ValueError(
            f"Shape mismatch: W_true {W_true.shape} vs W_hat {W_hat.shape}"
        )
    
    # Compute optimal scaling
    if rescale:
        alpha = optimal_scale_factor(W_true, W_hat)
        W_tilde = alpha * W_hat
    else:
        alpha = 1.0
        W_tilde = W_hat.copy()
    
    # Compute errors
    diff = W_true - W_tilde
    error_raw = np.linalg.norm(diff, ord='fro')
    norm_true = np.linalg.norm(W_true, ord='fro')
    
    if norm_true < 1e-12:
        warnings.warn("W_true is nearly zero, cannot normalize")
        delta = np.nan
    else:
        delta = error_raw / norm_true
    
    return {
        'delta': delta,
        'alpha': alpha,
        'error_raw': error_raw,
        'norm_true': norm_true,
    }


def compute_bias_variance_decomposition(
    W_true: np.ndarray,
    W_hat_list: List[np.ndarray],
    rescale: bool = True,
) -> Dict[str, float]:
    """
    Compute bias-variance decomposition from multiple trials.
    
    For K trials with inferred weights W_hat^(k):
    1. Rescale each: W_tilde^(k) = α^(k) W_hat^(k)
    2. Compute mean: W_bar = (1/K) Σ_k W_tilde^(k)
    3. Bias error: Δ_b = ||W_true - W_bar||_F / ||W_true||_F
    4. Variance error: Δ_v = ||W_tilde - W_bar||_F / ||W_true||_F
       (averaged over trials)
    
    Args:
        W_true: Ground truth connectivity [N_obs, N_obs]
        W_hat_list: List of K inferred connectivity matrices
        rescale: If True, rescale each trial independently
    
    Returns:
        Dictionary containing:
            'delta_b': Bias error
            'delta_v': Variance error (RMS over trials)
            'delta_total': Total error (should match mean of individual Δ)
            'theta_b': Bias angle (see compute_bias_angle)
            'W_bar': Mean rescaled estimate
            'alpha_list': List of scaling factors for each trial
    """
    K = len(W_hat_list)
    if K == 0:
        raise ValueError("W_hat_list is empty")
    
    # Check shapes
    for k, W_hat in enumerate(W_hat_list):
        if W_hat.shape != W_true.shape:
            raise ValueError(
                f"Trial {k}: shape mismatch {W_hat.shape} vs {W_true.shape}"
            )
    
    # Step 1: Rescale each trial
    W_tilde_list = []
    alpha_list = []
    
    for W_hat in W_hat_list:
        if rescale:
            alpha = optimal_scale_factor(W_true, W_hat)
            W_tilde = alpha * W_hat
        else:
            alpha = 1.0
            W_tilde = W_hat.copy()
        
        W_tilde_list.append(W_tilde)
        alpha_list.append(alpha)
    
    # Step 2: Compute mean
    W_bar = np.mean(W_tilde_list, axis=0)
    
    # Step 3: Compute bias error
    norm_true = np.linalg.norm(W_true, ord='fro')
    
    if norm_true < 1e-12:
        warnings.warn("W_true is nearly zero")
        return {
            'delta_b': np.nan,
            'delta_v': np.nan,
            'delta_total': np.nan,
            'theta_b': np.nan,
            'W_bar': W_bar,
            'alpha_list': alpha_list,
        }
    
    bias_error = np.linalg.norm(W_true - W_bar, ord='fro') / norm_true
    
    # Step 4: Compute variance error (RMS over trials)
    variance_errors = []
    for W_tilde in W_tilde_list:
        var_err = np.linalg.norm(W_tilde - W_bar, ord='fro') / norm_true
        variance_errors.append(var_err)
    
    variance_error = np.sqrt(np.mean(np.array(variance_errors) ** 2))
    
    # Total error (should match mean of individual deltas)
    total_error = np.sqrt(bias_error**2 + variance_error**2)
    
    # Compute bias angle
    theta_b = compute_bias_angle(bias_error, variance_error)
    
    return {
        'delta_b': bias_error,
        'delta_v': variance_error,
        'delta_total': total_error,
        'theta_b': theta_b,
        'W_bar': W_bar,
        'alpha_list': alpha_list,
    }


def compute_bias_angle(delta_b: float, delta_v: float) -> float:
    """
    Compute bias angle θ_b ∈ [0, 1].
    
    θ_b = (1/(π/2)) * arctan(Δ_b / Δ_v)
    
    - θ_b ≈ 0: Error is dominated by variance (sampling noise)
    - θ_b ≈ 1: Error is dominated by bias (systematic error)
    
    Args:
        delta_b: Bias error
        delta_v: Variance error
    
    Returns:
        theta_b: Bias angle in [0, 1]
    """
    if delta_v < 1e-12:
        # Pure bias (no variance)
        return 1.0
    
    if delta_b < 1e-12:
        # Pure variance (no bias)
        return 0.0
    
    theta_b = (2.0 / np.pi) * np.arctan(delta_b / delta_v)
    
    # Ensure in [0, 1]
    theta_b = np.clip(theta_b, 0.0, 1.0)
    
    return theta_b


def compute_all_weight_metrics(
    W_true: np.ndarray,
    W_hat_list: List[np.ndarray],
    rescale: bool = True,
) -> Dict[str, float]:
    """
    Compute all weight-based metrics from multiple trials.
    
    Args:
        W_true: Ground truth connectivity
        W_hat_list: List of inferred connectivity matrices
        rescale: Whether to rescale estimates
    
    Returns:
        Dictionary with all metrics
    """
    # Individual trial errors
    delta_list = []
    for W_hat in W_hat_list:
        result = compute_normalized_error(W_true, W_hat, rescale=rescale)
        delta_list.append(result['delta'])
    
    # Bias-variance decomposition
    bv_result = compute_bias_variance_decomposition(
        W_true, W_hat_list, rescale=rescale
    )
    
    # Aggregate
    metrics = {
        # Mean and std of individual trials
        'delta_mean': np.mean(delta_list),
        'delta_std': np.std(delta_list),
        'delta_median': np.median(delta_list),
        'delta_min': np.min(delta_list),
        'delta_max': np.max(delta_list),
        
        # Bias-variance decomposition
        'delta_b': bv_result['delta_b'],
        'delta_v': bv_result['delta_v'],
        'delta_total': bv_result['delta_total'],
        'theta_b': bv_result['theta_b'],
        
        # Number of trials
        'n_trials': len(W_hat_list),
    }
    
    return metrics