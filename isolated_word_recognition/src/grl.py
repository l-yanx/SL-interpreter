"""
Gradient Reversal Layer (GRL) for signer adversarial training.

Forward: identity
Backward: -lambda_grl * gradient
"""
import torch
from torch.autograd import Function


class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, lambda_grl):
        ctx.lambda_grl = lambda_grl
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_grl * grad_output, None


def grad_reverse(x, lambda_grl):
    return GradientReversalFunction.apply(x, lambda_grl)
