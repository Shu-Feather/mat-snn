"""
Unit tests for benchmark metrics.
"""

import pytest
import numpy as np
from mat_snn.benchmark.metrics import (
    compute_normalized_error,
    compute_bias_variance_decomposition,
    compute_bias_angle,
    compute_connection_detection_auc,
    compute_sign_accuracy,
    optimal_scale_factor,
)


def test_optimal_scale_factor():
    """Test optimal scaling factor computation."""
    # Perfect alignment
    W_true = np.random.randn(10, 10)
    W_hat = W_true.copy()
    
    alpha = optimal_scale_factor(W_true, W_hat)
    assert np.isclose(alpha, 1.0)
    
    # Scaled version
    W_hat_scaled = 2.0 * W_true
    alpha = optimal_scale_factor(W_true, W_hat_scaled)
    assert np.isclose(alpha, 0.5)


def test_normalized_error():
    """Test normalized error computation."""
    N = 20
    W_true = np.random.randn(N, N)
    
    # Perfect inference
    W_hat = W_true.copy()
    result = compute_normalized_error(W_true, W_hat, rescale=False)
    assert np.isclose(result['delta'], 0.0)
    
    # Scaled inference
    W_hat_scaled = 3.0 * W_true
    result = compute_normalized_error(W_true, W_hat_scaled, rescale=True)
    assert np.isclose(result['delta'], 0.0)  # Should be 0 after rescaling
    assert np.isclose(result['alpha'], 1.0 / 3.0)
    
    # Random inference (high error)
    W_random = np.random.randn(N, N)
    result = compute_normalized_error(W_true, W_random, rescale=False)
    assert result['delta'] > 0.5  # Should have significant error


def test_bias_variance_decomposition():
    """Test bias-variance decomposition."""
    N = 15
    W_true = np.random.randn(N, N)
    
    # Generate multiple trials with bias and variance
    n_trials = 10
    bias_offset = 0.5
    noise_level = 0.1
    
    W_hat_list = []
    for _ in range(n_trials):
        W_hat = W_true + bias_offset + noise_level * np.random.randn(N, N)
        W_hat_list.append(W_hat)
    
    result = compute_bias_variance_decomposition(W_true, W_hat_list, rescale=False)
    
    # Check that bias and variance are positive
    assert result['delta_b'] > 0
    assert result['delta_v'] > 0
    
    # Bias should be larger than variance in this case
    assert result['delta_b'] > result['delta_v']
    
    # Theta_b should be closer to 1 (bias-dominant)
    assert result['theta_b'] > 0.5


def test_bias_angle():
    """Test bias angle computation."""
    # Pure bias (no variance)
    theta = compute_bias_angle(delta_b=1.0, delta_v=0.0)
    assert np.isclose(theta, 1.0)
    
    # Pure variance (no bias)
    theta = compute_bias_angle(delta_b=0.0, delta_v=1.0)
    assert np.isclose(theta, 0.0)
    
    # Equal bias and variance
    theta = compute_bias_angle(delta_b=1.0, delta_v=1.0)
    assert 0.4 < theta < 0.6  # Should be around 0.5


def test_connection_detection_auc():
    """Test connection detection AUC."""
    N = 25
    
    # Create ground truth with known sparsity
    W_true = np.zeros((N, N))
    # Add 30% connections
    n_connections = int(0.3 * N * (N - 1))
    idx = np.random.choice(N * N, size=n_connections, replace=False)
    W_true.flat[idx] = np.random.randn(n_connections)
    np.fill_diagonal(W_true, 0)
    
    # Perfect inference
    W_hat = W_true.copy()
    result = compute_connection_detection_auc(W_true, W_hat)
    assert np.isclose(result['roc_auc'], 1.0)
    assert result['sparsity'] > 0.6
    
    # Random inference
    W_random = np.random.randn(N, N)
    np.fill_diagonal(W_random, 0)
    result = compute_connection_detection_auc(W_true, W_random)
    assert 0.4 < result['roc_auc'] < 0.6  # Should be around chance


def test_sign_accuracy():
    """Test sign accuracy computation."""
    N = 20
    
    # Create ground truth with E and I connections
    W_true = np.zeros((N, N))
    
    # Add excitatory connections (positive)
    exc_idx = np.random.choice(N * N, size=50, replace=False)
    W_true.flat[exc_idx] = np.abs(np.random.randn(50))
    
    # Add inhibitory connections (negative)
    inh_idx = np.random.choice(N * N, size=50, replace=False)
    W_true.flat[inh_idx] = -np.abs(np.random.randn(50))
    
    np.fill_diagonal(W_true, 0)
    
    # Perfect sign inference
    W_hat = W_true.copy()
    result = compute_sign_accuracy(W_true, W_hat)
    assert np.isclose(result['sign_accuracy'], 1.0)
    
    # Flip all signs (worst case)
    W_hat_flipped = -W_true
    result = compute_sign_accuracy(W_true, W_hat_flipped)
    assert np.isclose(result['sign_accuracy'], 0.0)


def test_metrics_shape_validation():
    """Test that metrics properly validate input shapes."""
    W_true = np.random.randn(10, 10)
    W_hat_wrong = np.random.randn(15, 15)
    
    with pytest.raises(ValueError):
        compute_normalized_error(W_true, W_hat_wrong)
    
    with pytest.raises(ValueError):
        compute_connection_detection_auc(W_true, W_hat_wrong)
    
    with pytest.raises(ValueError):
        compute_sign_accuracy(W_true, W_hat_wrong)


def test_metrics_with_nans():
    """Test metrics behavior with NaN values."""
    N = 10
    W_true = np.random.randn(N, N)
    W_hat = W_true.copy()
    
    # Introduce some NaNs
    W_hat[0, 0] = np.nan
    W_hat[5, 5] = np.nan
    
    # Metrics should handle NaNs gracefully (or raise clear errors)
    # Depending on implementation, you might want to handle this differently
    # For now, let's just check it doesn't crash
    try:
        result = compute_normalized_error(W_true, W_hat)
        # If it doesn't raise, the result might be NaN
        assert np.isnan(result['delta']) or result['delta'] >= 0
    except ValueError:
        # It's also acceptable to raise an error
        pass


if __name__ == '__main__':
    pytest.main([__file__, '-v'])