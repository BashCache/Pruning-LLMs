# collectors/__init__.py

"""Collectors for calibration-time statistics used by pruning methods.

ActivationCollector  -> per-feature L2 input norms  (Wanda)
HessianCollector     -> X^T X Hessian matrices       (SparseGPT)
GradientCollector    -> K-FAC covariance (CovA, CovG) (LLM-Pruner / EigenDamage)
"""

from collectors.activation_collector import ActivationCollector
from collectors.hessian_collector    import HessianCollector
from collectors.gradient_collector   import GradientCollector

__all__ = [
    "ActivationCollector",
    "HessianCollector",
    "GradientCollector",
]
