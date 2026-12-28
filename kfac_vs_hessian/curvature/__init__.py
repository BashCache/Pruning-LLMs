from .base import (
    BlockSpec,
    CurvatureEstimator,
    block_grad,
    block_hvp,
    compute_damping_value,
    explicit_block_hessian,
    flatten_vec,
    get_target_blocks,
    unflatten_vec,
)
from .diag_fisher import DiagFisherEstimator, default_sampled_label_loss, iter_single_sequences
from .ekfac import EKFACEstimator
from .exact_hessian import ExactHessianEstimator
from .kfac import KFACEstimator, TimestepWeightedKFACEstimator, compute_timestep_weights
from .obd import OBDEstimator
from .obs import OBSEstimator
from .sparsegpt import SparseGPTEstimator
from .woodfisher import WoodFisherEstimator

CURVATURE_REGISTRY = {
    "exact_hessian": ExactHessianEstimator,
    "obd": OBDEstimator,
    "diag_fisher": DiagFisherEstimator,
    "obs": OBSEstimator,
    "woodfisher": WoodFisherEstimator,
    "kfac": KFACEstimator,
    "ekfac": EKFACEstimator,
    "sparsegpt": SparseGPTEstimator,
}

__all__ = [
    "BlockSpec",
    "CurvatureEstimator",
    "CURVATURE_REGISTRY",
    "ExactHessianEstimator",
    "OBDEstimator",
    "DiagFisherEstimator",
    "OBSEstimator",
    "WoodFisherEstimator",
    "KFACEstimator",
    "TimestepWeightedKFACEstimator",
    "EKFACEstimator",
    "SparseGPTEstimator",
    "block_grad",
    "block_hvp",
    "compute_damping_value",
    "compute_timestep_weights",
    "default_sampled_label_loss",
    "explicit_block_hessian",
    "flatten_vec",
    "get_target_blocks",
    "iter_single_sequences",
    "unflatten_vec",
]
