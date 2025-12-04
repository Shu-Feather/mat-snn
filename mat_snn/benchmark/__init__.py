"""
MAT-SNN Benchmark Framework

Comprehensive tools for evaluating circuit inference algorithms.

Main components:
    - configs: Benchmark configuration management
    - runner: Batch simulation execution
    - eval_circuit: Circuit inference evaluation with full metrics suite
    - metrics: Comprehensive metrics (Δ, Δ_b, Δ_v, θ_b, AUC, SignAcc, etc.)
    - visualization: Plotting and visualization tools
    - comparison: Statistical comparison of multiple methods
"""

from .configs import (
    BenchmarkConfig,
    NetworkConfig,
    get_default_benchmark_config,
    get_quick_test_config,
    get_large_scale_config,
)

from .runner import (
    BenchmarkRunner,
    load_benchmark_results,
    load_simulation_data,
)

from .eval_circuit import (
    CircuitInferenceEvaluator,
    evaluate_on_benchmark,
    create_metrics_heatmap_data,
    naive_correlation_inference,
    random_inference,
)

from .metrics import (
    # Weight metrics
    compute_normalized_error,
    compute_bias_variance_decomposition,
    compute_bias_angle,
    optimal_scale_factor,
    
    # Detection metrics
    compute_connection_detection_auc,
    compute_sign_accuracy,
    compute_ei_specific_sign_accuracy,
    
    # Structural metrics
    compute_rank_correlation,
    compute_pearson_correlation,
    
    # Aggregation
    aggregate_multiple_trials,
    MetricsAggregator,
)

from .visualization import (
    plot_metrics_heatmap,
    plot_metrics_curves,
    plot_bias_variance_decomposition,
    plot_comprehensive_summary,
)

from .comparison import (
    load_multiple_evaluations,
    create_comparison_dataframe,
    compute_method_rankings,
    statistical_comparison_table,
    generate_comparison_report,
    plot_performance_profile,
    critical_difference_diagram,
)

__all__ = [
    # Configs
    'BenchmarkConfig',
    'NetworkConfig',
    'get_default_benchmark_config',
    'get_quick_test_config',
    'get_large_scale_config',
    
    # Runner
    'BenchmarkRunner',
    'load_benchmark_results',
    'load_simulation_data',
    
    # Evaluation
    'CircuitInferenceEvaluator',
    'evaluate_on_benchmark',
    'create_metrics_heatmap_data',
    
    # Baseline methods
    'naive_correlation_inference',
    'random_inference',
    
    # Metrics
    'compute_normalized_error',
    'compute_bias_variance_decomposition',
    'compute_bias_angle',
    'optimal_scale_factor',
    'compute_connection_detection_auc',
    'compute_sign_accuracy',
    'compute_ei_specific_sign_accuracy',
    'compute_rank_correlation',
    'compute_pearson_correlation',
    'aggregate_multiple_trials',
    'MetricsAggregator',
    
    # Visualization
    'plot_metrics_heatmap',
    'plot_metrics_curves',
    'plot_bias_variance_decomposition',
    'plot_comprehensive_summary',
    
    # Comparison
    'load_multiple_evaluations',
    'create_comparison_dataframe',
    'compute_method_rankings',
    'statistical_comparison_table',
    'generate_comparison_report',
    'plot_performance_profile',
    'critical_difference_diagram',
]