from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from enum import Enum

class SparsityType(Enum):
    UNSTRUCTURED  = "unstructured"
    STRUCTURED    = "structured"
    SEMI_STRUCTURED = "semi_structured" 

class SparsityScope(Enum):
    GLOBAL           = "global"
    LOCAL            = "local"
    LAYERWISE_CUSTOM = "layerwise_custom"

@dataclass
class CalibrationConfig:
    dataset    : str = "c4"
    num_samples: int = 128
    seq_len    : int = 2048
    batch_size : int = 1
    seed       : int = 42

@dataclass
class SparsityConfig:
    sparsity_type     : SparsityType  = SparsityType.UNSTRUCTURED
    scope             : SparsityScope = SparsityScope.GLOBAL
    target_sparsity   : float         = 0.5
    layer_sparsity_map: Dict[str, float] = field(default_factory=dict)
    # Structured-specific
    structured_dim    : int           = 0      # 0 = row, 1 = col
    # Semi-structured (N:M)
    n                 : int           = 2
    m                 : int           = 4

@dataclass
class EvalConfig:
    datasets: List[str] = field(default_factory=lambda: ["wikitext2", "c4"])
    tasks   : List[str] = field(default_factory=lambda: ["piqa", "hellaswag"])
    seq_len : int       = 2048
    batch_size: int     = 8

@dataclass
class EfficiencyConfig:
    seq_len             : int  = 512
    batch_size          : int  = 1
    warmup              : int  = 5
    repeats             : int  = 10
    generate_new_tokens : int  = 32
    measure_generate    : bool = True
    measure_prefill     : bool = True

@dataclass
class PruningConfig:
    # Required
    method              : str = "wanda"
    model_name_or_path  : str = ""

    # Sub-configs
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    sparsity   : SparsityConfig    = field(default_factory=SparsityConfig)
    eval       : EvalConfig        = field(default_factory=EvalConfig)
    efficiency : EfficiencyConfig  = field(default_factory=EfficiencyConfig)

    # Layer selection
    layers_to_prune: List[str] = field(default_factory=list)   # empty = all
    layers_to_skip : List[str] = field(default_factory=list)

    # Method-specific pass-through kwargs
    method_kwargs: Dict[str, Any] = field(default_factory=dict)

    # Runtime
    device    : str  = "cuda"
    dtype     : str  = "float16"
    seed      : int  = 42
    output_dir: str  = "./pruned_model"
    save_model: bool = True
    save_sparse: bool = False