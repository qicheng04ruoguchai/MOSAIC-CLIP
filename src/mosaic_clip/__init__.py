"""Public API for the released MOSAIC-CLIP implementation."""

from .routing.class_marginal_router.model import (
    ClassMarginalRouter,
    class_posterior_owner_marginal,
    exposed_class_mask,
)
from .evaluation.metrics import SessionEvaluator

__all__ = [
    "ClassMarginalRouter",
    "SessionEvaluator",
    "class_posterior_owner_marginal",
    "exposed_class_mask",
]

__version__ = "1.0.0"
