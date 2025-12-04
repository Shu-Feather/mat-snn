# MAT-SNN: Multi-timescale Adaptive Threshold Spiking Neural Network

A PyTorch implementation of the MAT (Multi-timescale Adaptive Threshold) neuron model with recurrent connectivity, designed for both **simulation** and **gradient-based training**.

## Features

- ✅ **Exact C++ parity**: Neuron dynamics match the original C++ implementation
- ✅ **GPU acceleration**: Efficient batch simulation on CUDA
- ✅ **Surrogate gradients**: Train with BPTT using multiple surrogate functions
- ✅ **Flexible architecture**: Modular design for easy extension
- ✅ **Benchmark-ready**: Built-in tools for systematic parameter sweeps
- ✅ **Comprehensive metrics**: Firing rate, Lv, CV, correlations, etc.

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/mat_snn.git
cd mat_snn

# Install in development mode
pip install -e .
```markdown
# Or install dependencies directly
pip install torch numpy matplotlib scipy tqdm
```

## Quick Start

### Single Neuron Simulation

```python
import torch
from mat_snn.core import MATNeuronParams, MATNeuronCore, simulate_single_neuron

# Create neuron with default parameters
params = MATNeuronParams()
neuron = MATNeuronCore(params, device='cuda')

# Constant input current
I_input = torch.ones(10000, 1) * 1.5  # 1.5 nA for 1000 ms

# Simulate
results = simulate_single_neuron(
    neuron, T_steps=10000, I_ext_seq=I_input, is_excitatory=True
)

# Analyze
print(f"Firing rate: {results['spikes'].sum() / 1.0:.2f} Hz")
```

### Recurrent Network Simulation

```python
from mat_snn.core import (
    MATNeuronParams, RecurrentParams, MATNeuronCore,
    MATRecurrentCore, generate_connectivity, simulate_recurrent
)

# Network parameters
neuron_params = MATNeuronParams()
recurrent_params = RecurrentParams(N_e=200, N_i=50)

# Create network
neuron_core = MATNeuronCore(neuron_params, device='cuda')
conn = generate_connectivity(recurrent_params, device='cuda', seed=42)
network = MATRecurrentCore(neuron_core, conn, recurrent_params, device='cuda')

# Reset and simulate
network.reset_state(batch_size=1)
results = simulate_recurrent(
    network, T_steps=50000, record_spikes=True, discard_steps=10000
)

# Results
print(f"Mean firing rate: {results['firing_rates'].mean():.2f} Hz")
```

### Training Example

```python
import torch.nn as nn
import torch.optim as optim
from mat_snn.core import MATNeuronCore, MATRecurrentCore

# Create trainable network (see examples/03_train_rate_regression.py)
model = TrainableRateNetwork(n_inputs=10, n_recurrent_e=100, n_recurrent_i=25, ...)

# Train with surrogate gradients
optimizer = optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(100):
    y_pred = model(X_batch, T_steps=100)  # Forward pass with BPTT
    loss = nn.MSELoss()(y_pred, y_target)
    loss.backward()  # Gradients through spikes!
    optimizer.step()
```

## Project Structure

```
mat_snn/
├── core/                    # Core implementations
│   ├── params.py           # Parameter definitions
│   ├── neuron.py           # MAT neuron dynamics
│   ├── recurrent.py        # Recurrent network + ring buffer
│   ├── surrogate.py        # Surrogate gradient functions
│   ├── encoding.py         # Input encoders
│   ├── metrics.py          # Analysis tools
│   └── simulate.py         # High-level simulation API
│
├── viz/                     # Visualization
│   ├── raster.py           # Spike raster plots
│   └── summary.py          # Statistics plots
│
├── training/                # Training utilities
│   ├── datasets.py         # Task generators
│   ├── objectives.py       # Loss functions
│   └── loops.py            # Training loops
│
└── benchmark/               # Benchmark tools
    ├── configs.py          # Parameter sweep configs
    ├── runner.py           # Batch simulation runner
    └── eval_circuit.py     # Circuit inference evaluation
```

## Examples

Run the examples to see the framework in action:

```bash
# Single neuron dynamics
python examples/01_single_neuron.py

# Recurrent network simulation
python examples/02_random_recurrent_sim.py

# Training with surrogate gradients
python examples/03_train_rate_regression.py

# Benchmark parameter sweep
python examples/04_benchmark_sweep.py

# Inference
python examples/05_benchmark_with_inference.py
```

## MAT Model Details

The MAT neuron implements:

**Membrane potential:**
```
τ_m dV/dt = -(V - E_L) + R_m I_total + σ_V √(2 * τ_m) ξ_V(t)
```

**Synaptic currents:**
```
τ_E dI_E/dt = -I_E + Σ W_ij δ(t - t_j - d_ij)
τ_I dI_I/dt = -I_I + Σ W_ij δ(t - t_j - d_ij)
```

**Adaptive threshold:**
```
θ(t) = ω + Σ_k u_k(t)
τ_k du_k/dt = -u_k

Spike when V(t) ≥ θ(t), then:
  u_k(t+) = u_k(t-) + α_k
```

**Two timescales:**
- Fast adaptation: τ₁ = 10 ms (sodium channel inactivation)
- Slow adaptation: τ₂ = 200 ms (calcium-activated potassium)

## Key Parameters

### Neuron Parameters

| Parameter | Excitatory | Inhibitory | Unit |
|-----------|-----------|-----------|------|
| τ_m | 20 | 10 | ms |
| E_L | -70 | -70 | mV |
| R_m | 10 | 10 | MΩ |
| ω | -55 | -57 | mV |
| α₁ | ~N(1.5, 0.25²) | 3.0 | mV |
| α₂ | 0.5 | 0.0 | mV |

### Network Parameters

| Parameter | Value |
|-----------|-------|
| N_e | 200 |
| N_i | 50 |
| p_EE | 0.125 |
| p_IE | 0.25 |
| Delay (E) | U(3, 5) ms |
| Delay (I) | U(2, 4) ms |

## Benchmark Usage

For systematic parameter exploration:

```python
from mat_snn.benchmark import run_benchmark_sweep

results = run_benchmark_sweep(
    recurrent_scales=[0.5, 1.0, 1.5],
    missing_fracs=[0.0, 0.3, 0.6, 0.9],
    n_repeats=5,
    base_output_dir='my_benchmark'
)
```

This generates:
```
my_benchmark/
├── rs_0.50_miss_0.00_rep_0/
│   ├── spikes.npy
│   ├── W.npy
│   ├── mask.npy
│   └── meta.json
├── rs_0.50_miss_0.30_rep_0/
└── ...
```

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

Or individual test files:

```bash
python tests/test_single_neuron.py
python tests/test_recurrent_dynamics.py
python tests/test_metrics.py
```

## Performance

Typical performance on NVIDIA H00 GPU:



*Note: Speedup increases with network size due to better GPU utilization.*

## Surrogate Gradients

Multiple surrogate functions available:

```python
from mat_snn.core import (
    spike_fn,          # SuperSpike (default)
    spike_fn_exp,      # Exponential
    spike_fn_sigmoid,  # Sigmoid
    spike_fn_atan,     # Arctangent
    spike_fn_ste,      # Straight-through
)

# Use custom surrogate
neuron = MATNeuronCore(params, spike_grad_fn=spike_fn_exp)
```

## Citation

If you use this code in your research, please cite:

```bibtex
@software{mat_snn2024,
  title = {MAT-SNN: Multi-timescale Adaptive Threshold Spiking Neural Network},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/mat_snn}
}
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- Original C++ implementation by [Original Author]
- Inspired by SpikingJelly framework
- SuperSpike surrogate from Zenke & Ganguli (2018)

## Roadmap

- [ ] SpikingJelly compatibility layer
- [ ] STDP learning rules
- [ ] Spatial connectivity patterns
- [ ] Multi-compartment extensions
- [ ] Neuromorphic hardware export
- [ ] Pre-trained models

## Contact

For questions or issues, please open an issue on GitHub or contact [your.email@example.com].
