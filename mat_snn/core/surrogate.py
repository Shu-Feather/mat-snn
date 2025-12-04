"""
Surrogate gradient functions for spike generation.
Enables backpropagation through discrete spike events.
"""

import torch
import torch.nn as nn
from torch import Tensor
import math


class StraightThroughEstimator(torch.autograd.Function):
    """
    Simple straight-through estimator: forward = Heaviside, backward = identity.
    """
    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        return (x >= 0).to(x.dtype)
    
    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tensor:
        return grad_output


class SuperSpike(torch.autograd.Function):
    """
    SuperSpike surrogate gradient.
    Reference: Zenke & Ganguli (2018)
    
    Gradient: g(x) = 1 / (β|x| + 1)^2
    """
    scale = 100.0  # Scale factor for gradient
    
    @staticmethod
    def forward(ctx, x: Tensor, beta: float = 1.0) -> Tensor:
        ctx.save_for_backward(x)
        ctx.beta = beta
        return (x >= 0).to(x.dtype)
    
    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, None]:
        x, = ctx.saved_tensors
        beta = ctx.beta
        grad = grad_output / (beta * x.abs() + 1.0).pow(2)
        return SuperSpike.scale * grad, None


class ExpSurrogate(torch.autograd.Function):
    """
    Exponential surrogate gradient.
    
    Gradient: g(x) = α * exp(-α|x|)
    """
    alpha = 5.0
    
    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        ctx.save_for_backward(x)
        return (x >= 0).to(x.dtype)
    
    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tensor:
        x, = ctx.saved_tensors
        grad = ExpSurrogate.alpha * torch.exp(-ExpSurrogate.alpha * x.abs())
        return grad_output * grad


class SigmoidSurrogate(torch.autograd.Function):
    """
    Sigmoid-based surrogate gradient.
    
    Gradient: g(x) = α * σ(αx) * (1 - σ(αx))
    """
    alpha = 10.0
    
    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        ctx.save_for_backward(x)
        return (x >= 0).to(x.dtype)
    
    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tensor:
        x, = ctx.saved_tensors
        sigmoid = torch.sigmoid(SigmoidSurrogate.alpha * x)
        grad = SigmoidSurrogate.alpha * sigmoid * (1 - sigmoid)
        return grad_output * grad


class ATan(torch.autograd.Function):
    """
    Arctangent surrogate gradient.
    
    Gradient: g(x) = α / (1 + (παx)^2)
    """
    alpha = 2.0
    
    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        ctx.save_for_backward(x)
        return (x >= 0).to(x.dtype)
    
    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tensor:
        x, = ctx.saved_tensors
        grad = ATan.alpha / (1 + (math.pi * ATan.alpha * x).pow(2))
        return grad_output * grad


# Default surrogate function
def spike_fn(x: Tensor) -> Tensor:
    """
    Default spike function with surrogate gradient.
    Uses SuperSpike by default.
    
    Args:
        x: Membrane potential minus threshold
    
    Returns:
        Spike tensor (0 or 1)
    """
    return SuperSpike.apply(x, 1.0)


def spike_fn_exp(x: Tensor) -> Tensor:
    """Exponential surrogate."""
    return ExpSurrogate.apply(x)


def spike_fn_sigmoid(x: Tensor) -> Tensor:
    """Sigmoid surrogate."""
    return SigmoidSurrogate.apply(x)


def spike_fn_atan(x: Tensor) -> Tensor:
    """Arctangent surrogate."""
    return ATan.apply(x)


def spike_fn_ste(x: Tensor) -> Tensor:
    """Straight-through estimator."""
    return StraightThroughEstimator.apply(x)