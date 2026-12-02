"""Numerically stable diagonal-Gaussian overlap for causal partitions."""

from __future__ import annotations
import torch
from torch import Tensor


def regularized_diagonal_variance(
    m2: Tensor, count: int | Tensor, *, floor: float = 1e-4,
    prior_variance: float = 1e-3, prior_strength: float = 2.0,
) -> Tensor:
    n=torch.as_tensor(count,device=m2.device,dtype=m2.dtype)
    degrees=(n-1).clamp_min(0)
    sample=m2/degrees.clamp_min(1)
    value=(degrees*sample+float(prior_strength)*float(prior_variance))/(degrees+float(prior_strength))
    return value.clamp_min(float(floor))


def bhattacharyya_distance_diag(mean_a:Tensor,var_a:Tensor,mean_b:Tensor,var_b:Tensor,eps:float=1e-12)->Tensor:
    va=var_a.clamp_min(eps);vb=var_b.clamp_min(eps);average=0.5*(va+vb)
    location=0.125*((mean_a-mean_b).square()/average).sum(-1)
    scale=0.5*(torch.log(average).sum(-1)-0.5*(torch.log(va).sum(-1)+torch.log(vb).sum(-1)))
    return (location+scale).clamp_min(0)


def bhattacharyya_overlap_diag(mean_a:Tensor,var_a:Tensor,mean_b:Tensor,var_b:Tensor)->Tensor:
    return torch.exp(-bhattacharyya_distance_diag(mean_a,var_a,mean_b,var_b)).clamp(0,1)

