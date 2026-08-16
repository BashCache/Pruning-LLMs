# strategies/__init__.py

from config.base_config import SparsityType
from strategies.unstructured   import UnstructuredStrategy
from strategies.structured     import StructuredStrategy
from strategies.semi_structured import SemiStructuredStrategy

STRATEGY_MAP = {
    SparsityType.UNSTRUCTURED   : UnstructuredStrategy,
    SparsityType.STRUCTURED     : StructuredStrategy,
    SparsityType.SEMI_STRUCTURED: SemiStructuredStrategy,
}

def get_strategy(config):
    cls = STRATEGY_MAP.get(config.sparsity.sparsity_type)
    if cls is None:
        raise ValueError(f"Unknown sparsity type: {config.sparsity.sparsity_type}")
    return cls(config)