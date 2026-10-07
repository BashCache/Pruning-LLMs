from config.base_config import SparsityType
from strategies.structured     import StructuredStrategy
STRATEGY_MAP = {
    SparsityType.STRUCTURED     : StructuredStrategy,
}

def get_strategy(config):
    cls = STRATEGY_MAP.get(config.sparsity.sparsity_type)
    if cls is None:
        raise ValueError(f"Unknown sparsity type: {config.sparsity.sparsity_type}")
    return cls(config)