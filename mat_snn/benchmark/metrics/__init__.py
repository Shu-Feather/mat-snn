"""
Comprehensive metrics for circuit inference evaluation.

Main metrics:
    - Δ(r,m): Normalized weight error
    - Δ_b(r,m): Bias error
    - Δ_v(r,m): Variance error
    - θ_b(r,m): Bias angle

Auxiliary metrics:
    - AUC(r,m): ROC-AUC for connection detection
    - SignAcc(r,m): Sign accuracy for E/I classification
"""

from .weight_metrics import (
    compute_normalized_error,
    compute_bias_variance_decomposition,
    compute_bias_angle,
    optimal_scale_factor,
)

from .detection_metrics import (
    compute_connection_detection_auc,
    compute_sign_accuracy,
    compute_ei_specific_sign_accuracy,
)

from .structural_metrics import (
    compute_rank_correlation,
    compute_pearson_correlation,
)

from .aggregation import (
    aggregate_multiple_trials,
    MetricsAggregator,
)

__all__ = [
    # Weight metrics
    'compute_normalized_error',
    'compute_bias_variance_decomposition',
    'compute_bias_angle',
    'optimal_scale_factor',
    
    # Detection metrics
    'compute_connection_detection_auc',
    'compute_sign_accuracy',
    'compute_ei_specific_sign_accuracy',
    
    # Structural metrics
    'compute_rank_correlation',
    'compute_pearson_correlation',
    
    # Aggregation
    'aggregate_multiple_trials',
    'MetricsAggregator',
]