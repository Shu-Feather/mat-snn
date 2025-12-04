"""
MAT-SNN Core Module
"""

from .params import MATNeuronParams, RecurrentParams, get_default_params
from .surrogate import (
    spike_fn, spike_fn_exp, spike_fn_sigmoid, spike_fn_atan, spike_fn_ste,
    SuperSpike, ExpSurrogate, SigmoidSurrogate, ATan, StraightThroughEstimator,
)
from .neuron import MATNeuronCore
from .recurrent import MATRecurrentCore, generate_connectivity
from .encoding import poisson_encode, rate_encode, temporal_encode, constant_current
from .metrics import (
    compute_firing_rate, compute_lv, compute_cv, compute_correlation,
    compute_population_rate, spikes_to_times,
)
from .simulate import simulate_recurrent, simulate_single_neuron

# GPU-optimized versions
from .neuron_optimized import MATNeuronOptimized
from .recurrent_optimized import MATRecurrentOptimized, generate_connectivity_optimized
from .simulate_optimized import simulate_recurrent_optimized, simulate_recurrent_multi_step

__all__ = [
    # Parameters
    'MATNeuronParams',
    'RecurrentParams',
    'get_default_params',
    
    # Surrogate gradients
    'spike_fn',
    'spike_fn_exp',
    'spike_fn_sigmoid',
    'spike_fn_atan',
    'spike_fn_ste',
    'SuperSpike',
    'ExpSurrogate',
    'SigmoidSurrogate',
    'ATan',
    'StraightThroughEstimator',
    
    # Core classes
    'MATNeuronCore',
    'MATRecurrentCore',
    'generate_connectivity',

    # GPU-optimized implementations
    'MATNeuronOptimized',
    'MATRecurrentOptimized',
    'generate_connectivity_optimized',
    
    # Encoding
    'poisson_encode',
    'rate_encode',
    'temporal_encode',
    'constant_current',
    
    # Metrics
    'compute_firing_rate',
    'compute_lv',
    'compute_cv',
    'compute_correlation',
    'compute_population_rate',
    'spikes_to_times',
    
    # Simulation
    'simulate_recurrent',
    'simulate_single_neuron',
]