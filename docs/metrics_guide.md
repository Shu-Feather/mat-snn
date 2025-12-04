# MAT-SNN Benchmark Metrics Guide

## Overview

This guide explains the comprehensive metrics suite for evaluating circuit inference algorithms on the MAT-SNN benchmark.

## Metric Categories

### 1. Primary Metrics

#### Δ(r, m): Normalized Weight Error

**Definition:**
```
Δ(r, m) = ||W_true - α* W_hat||_F / ||W_true||_F
```

where `α* = argmin_α ||W_true - α W_hat||_F^2` is the optimal scaling factor.

**Interpretation:**
- **Δ = 0**: Perfect recovery (after alignment)
- **Δ < 0.5**: Good recovery
- **Δ > 1**: Poor recovery (worse than predicting zeros)

**Key Properties:**
- Invariant to global scaling of W_hat
- Normalized by true connectivity strength
- Captures overall reconstruction quality

---

#### Δ_b(r, m): Bias Error

**Definition** (from K trials):
```
W_bar = (1/K) Σ_k α_k W_hat^(k)
Δ_b = ||W_true - W_bar||_F / ||W_true||_F
```

**Interpretation:**
- **High Δ_b**: Systematic error (even with infinite data, method would fail)
- **Low Δ_b**: Method is unbiased (error is due to finite sampling)

**Common causes of high bias:**
- Missing neurons breaking conditional independence
- Strong recurrent feedback creating effective couplings
- Model misspecification

---

#### Δ_v(r, m): Variance Error

**Definition:**
```
Δ_v = RMS_k[||α_k W_hat^(k) - W_bar||_F] / ||W_true||_F
```

**Interpretation:**
- **High Δ_v**: High trial-to-trial variability (needs more data or regularization)
- **Low Δ_v**: Consistent estimates across trials

**Relationship:**
```
Δ_total^2 ≈ Δ_b^2 + Δ_v^2
```

---

#### θ_b(r, m): Bias Angle

**Definition:**
```
θ_b = (2/π) arctan(Δ_b / Δ_v) ∈ [0, 1]
```

**Interpretation:**
- **θ_b ≈ 0**: Error is variance-dominated → collect more data
- **θ_b ≈ 1**: Error is bias-dominated → fix model or method
- **θ_b ≈ 0.5**: Balanced bias-variance tradeoff

**Use case:**
Answers the question: "Would more data help?"

---

### 2. Auxiliary Metrics

####  AUC(r, m): Connection Detection

**ROC-AUC:**
- Binary classification: connection exists (|W_true| > 0) vs. doesn't exist
- Score: |W_hat[i,j]| or other connectivity strength measure
- **AUC = 1**: Perfect detection
- **AUC = 0.5**: Chance level

**PR-AUC (Precision-Recall):**
- More informative for sparse networks
- Emphasizes performance on positive class (connections)

---

#### SignAcc(r, m): E/I Classification

**Overall sign accuracy:**
```
SignAcc = Pr[sign(W_true[i,j]) = sign(W_hat[i,j]) | W_true[i,j] ≠ 0]
```

**Type-specific:**
- `SignAcc_exc`: Accuracy on excitatory connections
- `SignAcc_inh`: Accuracy on inhibitory connections
- `SignAcc_EE, SignAcc_EI, ...`: By connection type

**Interpretation:**
- **SignAcc = 1**: Perfect E/I classification
- **SignAcc = 0.5**: Random guessing
- **SignAcc < 0.5**: Worse than random (systematic sign flipping)

---

```markdown
### 3. Structural Metrics

#### Spearman Rank Correlation (ρ_s)

**Definition:**
Rank correlation between `vec(W_true)` and `vec(W_hat)`

**Interpretation:**
- **ρ_s = 1**: Perfect rank preservation
- **ρ_s = 0**: No rank correlation
- **ρ_s = -1**: Perfect rank reversal

**Use case:**
- Checks if strongest connections in W_true are also strongest in W_hat
- More robust to outliers than Pearson correlation

---

#### Pearson Correlation (r)

**Definition:**
Linear correlation between `vec(W_true)` and `vec(W_hat)`

**Interpretation:**
- **r = 1**: Perfect linear relationship
- **r^2**: Fraction of variance explained

---

#### Top-K Overlap

**Definition:**
Among the k strongest connections in W_true, how many are also in the top-k of W_hat?

**Use case:**
- Important for applications that only care about strongest connections
- Less sensitive to errors in weak connections

---

## Evaluation Workflow

### Single-Trial Evaluation

```python
from mat_snn.benchmark.eval_circuit import CircuitInferenceEvaluator

# Load simulation
evaluator = CircuitInferenceEvaluator('path/to/simulation')

# Define your inference method
def my_inference(spikes, **kwargs):
    # Your code here
    return W_inferred

# Evaluate
metrics = evaluator.evaluate_method(my_inference)

print(f"Δ = {metrics['delta']:.4f}")
print(f"AUC = {metrics['roc_auc']:.4f}")
print(f"Sign Acc = {metrics['sign_accuracy']:.4f}")
```

### Multi-Trial Evaluation (Bias-Variance)

```python
# Evaluate with multiple trials
results = evaluator.evaluate_method_multiple_trials(
    my_inference,
    n_trials=10,
    different_seeds=True,
)

agg = results['aggregated']
print(f"Δ_b = {agg['delta_b']:.4f}")
print(f"Δ_v = {agg['delta_v']:.4f}")
print(f"θ_b = {agg['theta_b']:.4f}")
```

### Full Benchmark Evaluation

```python
from mat_snn.benchmark.eval_circuit import evaluate_on_benchmark

# Evaluate across all (r, m) conditions
results = evaluate_on_benchmark(
    benchmark_dir='benchmark_results',
    inference_fn=my_inference,
    n_trials_per_condition=5,
    verbose=True,
)

# Generate visualizations
from mat_snn.benchmark.visualization import plot_comprehensive_summary

plot_comprehensive_summary(
    results,
    save_dir='my_method_results',
    algorithm_name='My Method',
)
```

---

## Interpreting Results

### Typical Patterns

#### Pattern 1: Missing Neuron Effect

**Observation:**
```
Δ increases with m (missing fraction)
θ_b increases with m
```

**Interpretation:**
- Missing neurons introduce bias (cannot be fixed with more data)
- At high m, error is bias-dominated

**Recommendation:**
- Consider methods that model hidden variables
- Use regularization to reduce bias

---

#### Pattern 2: Recurrent Strength Effect

**Observation:**
```
Δ has U-shape vs r (minimum at r ≈ 1.0)
θ_b increases for r >> 1 or r << 1
```

**Interpretation:**
- At optimal r, network is in balanced regime
- Too strong/weak recurrence → model misspecification → bias

**Recommendation:**
- Methods should be robust across different dynamical regimes
- Consider adaptive inference strategies

---

#### Pattern 3: Variance-Dominated Error

**Observation:**
```
θ_b < 0.3 (low bias angle)
Δ_v >> Δ_b
```

**Interpretation:**
- Method is fundamentally sound (unbiased)
- Error is due to finite data

**Recommendation:**
- Collect more data
- Use stronger regularization
- Aggregate multiple trials

---

#### Pattern 4: Bias-Dominated Error

**Observation:**
```
θ_b > 0.7 (high bias angle)
Δ_b >> Δ_v
```

**Interpretation:**
- Method has systematic error
- More data won't help significantly

**Recommendation:**
- Check model assumptions
- Consider different inference algorithm
- Account for hidden variables

---

## Metric Visualization

### Heatmaps

**Primary visualization:**
```python
from mat_snn.benchmark.visualization import plot_metrics_heatmap

plot_metrics_heatmap(
    r_values, m_values, delta_grid,
    metric_name='Δ(r, m)',
    cmap='Reds',
    save_path='delta_heatmap.png',
)
```

**Interpretation:**
- X-axis: missing fraction (m)
- Y-axis: recurrent strength (r)
- Color: metric value
- Hot colors (red): worse performance
- Cool colors (blue/green): better performance

---

### Slices

**Fix one parameter, vary the other:**

```python
# Δ vs r (at m=0, no missing neurons)
plot_metrics_curves(
    results,
    metric_name='delta',
    plot_type='r_slice',
    fixed_m=0.0,
)

# Δ vs m (at r=1.0, standard recurrence)
plot_metrics_curves(
    results,
    metric_name='delta',
    plot_type='m_slice',
    fixed_r=1.0,
)
```

**Use case:**
- Understand how each parameter independently affects performance
- Compare multiple methods on same axes

---

### Bias-Variance Scatter

**Plot Δ_b vs Δ_v:**

```python
# Each point is one (r, m) condition
# Color indicates θ_b (bias angle)
```

**Interpretation:**
- Points on diagonal: balanced bias-variance
- Points above diagonal: bias-dominated
- Points below diagonal: variance-dominated

---

## Comparison Guidelines

### Comparing Methods

**Good comparison includes:**

1. **Same benchmark data**
   - Use identical (r, m) conditions
   - Same random seeds for fairness

2. **Multiple metrics**
   - Don't rely on Δ alone
   - Check AUC, sign accuracy, correlations

3. **Bias-variance analysis**
   - Run multiple trials (K ≥ 5)
   - Report θ_b to understand error sources

4. **Statistical significance**
   - Report mean ± std across trials
   - Consider bootstrap confidence intervals

---

### What Makes a Good Method?

**Criteria:**

1. **Low Δ across (r, m) space**
   - Robust to parameter variations

2. **Low θ_b (variance-dominated)**
   - Suggests method is fundamentally sound
   - Can improve with more data

3. **High AUC at high m**
   - Can detect connections despite missing neurons

4. **High sign accuracy**
   - Correctly identifies E vs I

5. **Graceful degradation**
   - Performance degrades smoothly as conditions worsen
   - No catastrophic failures

---

## Advanced Usage

### Custom Metrics

You can define custom metrics by implementing:

```python
def my_custom_metric(W_true: np.ndarray, W_hat: np.ndarray) -> float:
    """
    Your custom metric.
    
    Args:
        W_true: Ground truth [N, N]
        W_hat: Inferred [N, N]
    
    Returns:
        Metric value (float)
    """
    # Your implementation
    return metric_value

# Use in evaluation
from mat_snn.benchmark.metrics import MetricsAggregator

aggregator = MetricsAggregator(W_true)
for W_hat in W_hat_list:
    aggregator.add_trial(W_hat)
    # Compute your custom metric
    custom_val = my_custom_metric(W_true, W_hat)
```

---

### Type-Specific Analysis

**Analyze by connection type (E→E, E→I, I→E, I→I):**

```python
from mat_snn.benchmark.metrics import (
    compute_ei_specific_sign_accuracy,
    compute_weight_correlation_by_type,
)

# Need neuron type information
neuron_types = np.array([1]*N_e + [0]*N_i)  # 1=E, 0=I

# Type-specific sign accuracy
sign_results = compute_ei_specific_sign_accuracy(
    W_true, W_hat, neuron_types
)

print(f"E→E sign acc: {sign_results['sign_acc_EE']:.3f}")
print(f"E→I sign acc: {sign_results['sign_acc_EI']:.3f}")
print(f"I→E sign acc: {sign_results['sign_acc_IE']:.3f}")
print(f"I→I sign acc: {sign_results['sign_acc_II']:.3f}")
```

---

## Best Practices

### 1. Always Rescale

**Why:**
- Different methods output different scales
- Δ without rescaling can be misleading

**How:**
```python
compute_normalized_error(W_true, W_hat, rescale=True)
```

---

### 2. Use Multiple Trials for Bias-Variance

**Why:**
- Single trial only gives total error
- Can't distinguish bias from variance

**How:**
```python
# Use different random seeds
evaluate_method_multiple_trials(
    inference_fn,
    n_trials=10,
    different_seeds=True,
)
```

---

### 3. Report Confidence Intervals

**Why:**
- Metrics have uncertainty
- Important for statistical comparisons

**How:**
```python
# Results include mean and std
agg = results['aggregated']
print(f"Δ = {agg['delta_mean']:.3f} ± {agg['delta_std']:.3f}")
```

---

### 4. Check for Degeneracies

**Common issues:**

- **All zeros:** W_hat = 0 everywhere
  - Check if Δ ≈ 1.0 and AUC ≈ 0.5
  
- **All same sign:** W_hat all positive or all negative
  - Check sign_accuracy for each type
  
- **Single scale:** W_hat = c × I (identity)
  - Check rank correlation

---

## Troubleshooting

### Problem: Δ is NaN

**Possible causes:**
1. W_true is all zeros (shouldn't happen in real data)
2. W_hat contains NaN values
3. Numerical overflow in computation

**Solution:**
```python
# Check for NaN in inputs
assert not np.isnan(W_true).any()
assert not np.isnan(W_hat).any()

# Check for zeros
assert np.linalg.norm(W_true) > 1e-10
```

---

### Problem: AUC = 0.5 (chance level)

**Possible causes:**
1. W_hat is random or all same value
2. No true connections in W_true
3. Score type mismatch

**Solution:**
```python
# Check if W_hat has variation
print(f"W_hat std: {np.std(W_hat)}")

# Check true connection rate
connection_rate = (np.abs(W_true) > 0).mean()
print(f"Connection rate: {connection_rate:.2%}")

# Try different score types
compute_connection_detection_auc(
    W_true, W_hat,
    score_type='absolute'  # or 'raw', 'squared'
)
```

---

### Problem: Sign accuracy < 0.5

**Interpretation:**
- Worse than random → systematic sign flipping
- Method might be reversing E/I labels

**Solution:**
- Check if flipping all signs improves accuracy
- Review method's sign conventions
- Consider that method might be learning -W instead of W

---

## References

### Key Papers

1. **Bias-Variance Decomposition:**
   - Geman, S., Bienenstock, E., & Doursat, R. (1992). Neural networks and the bias/variance dilemma

2. **Network Inference Metrics:**
   - Timme, M., & Casadiego, J. (2014). Revealing networks from dynamics: an introduction

3. **Missing Data Effects:**
   - Vu, M.T., et al. (2020). A shared vision for machine learning in neuroscience

---

## Summary

**Quick Reference:**

| Metric | Range | Good Value | Measures |
|--------|-------|------------|----------|
| Δ | [0, ∞) | < 0.5 | Overall reconstruction error |
| Δ_b | [0, ∞) | < Δ_v | Systematic bias |
| Δ_v | [0, ∞) | Small | Random variability |
| θ_b | [0, 1] | < 0.3 | Bias dominance |
| AUC | [0, 1] | > 0.8 | Connection detection |
| SignAcc | [0, 1] | > 0.8 | E/I classification |
| ρ_s | [-1, 1] | > 0.7 | Rank preservation |

**Recommended workflow:**
1. Run benchmark with your method
2. Check Δ(r, m) heatmap for overall performance
3. Compute bias-variance (≥5 trials) to understand error sources
4. Examine AUC and SignAcc for detection/classification quality
5. Generate comprehensive plots for publication
