"""Default configuration values for diffusion-model evaluation."""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DiffusionEvalConfig:
    """Defaults shared by the LLaDA and Dream evaluation entry points."""

    # Common CLI settings
    model: Optional[str] = None
    llada_model_path: str = ""
    dream_model: str = "Dream-org/Dream-v0-Base-7B"
    peft_model: Optional[str] = None
    dtype: str = "bfloat16"
    device: str = "cuda"
    seed: int = 42
    trust_remote_code: bool = True
    log_level: str = "INFO"

    # Perplexity settings
    ppl_datasets: List[str] = field(default_factory=lambda: ["wikitext2", "c4"])
    llada_ppl_seq_len: int = 1024
    dream_ppl_seq_len: int = 512
    skip_ppl: bool = False

    # Shared lm-eval settings
    batch_size: int = 32
    mc_num: int = 128
    limit: Optional[int] = None
    output_path: Optional[str] = None

    # LLaDA task and generation settings
    llada_tasks: List[str] = field(
        default_factory=lambda: [
            "arc_easy",
            "winogrande",
            "piqa",
            "arc_challenge",
            "hellaswag",
            "boolq",
            "gsm8k",
        ]
    )
    is_check_greedy: bool = False
    llada_cfg: float = 0.5
    llada_steps: int = 256
    llada_gen_length: int = 1024
    llada_block_length: int = 1024
    llada_remasking: str = "low_confidence"

    # Dream task and generation settings
    dream_tasks: List[str] = field(default_factory=list)
    add_bos_token: bool = True
    max_length: int = 2048
    nll_type: str = "mc"
    no_add_bos_token: bool = False
    log_type: str = "ftb"
    sampling_eps: float = 1e-3
    dream_cfg: float = 1.5
    dream_steps: int = 256
    dream_gen_length: int = 256
    dream_gen_alg: str = "entropy"
    dream_gen_temperature: float = 0.0

    # Model and generation helper token defaults
    llada_mask_id: int = 126336
    dream_mask_token_id: int = 151666
    dream_bos_token_id: int = 151665
    dream_eos_token_id: int = 151643
    llada_generation_steps: int = 128
    llada_generation_length: int = 128
    llada_generation_block_length: int = 128
    llada_generation_temperature: float = 0.0
    llada_generation_cfg_scale: float = 0.0
    llada_generation_remasking: str = "low_confidence"
