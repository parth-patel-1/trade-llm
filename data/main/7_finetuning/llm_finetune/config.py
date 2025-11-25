
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import yaml

@dataclass
class DataConfig:
    path: str
    system_col: str = "system_prompt"
    user_col: str = "user"
    assistant_col: str = "assistant"
    shuffle: bool = True
    num_proc: int = 8

@dataclass
class ModelConfig:
    name_or_path: str
    trust_remote_code: bool = True
    use_qlora: bool = True
    load_in_8bit: bool = True
    load_in_4bit: bool = False
    bnb_8bit_use_double_quant: bool = False
    bnb_8bit_compute_dtype: str = "bfloat16"
    gradient_checkpointing: bool = True
    gradient_checkpointing_use_reentrant: bool = False

@dataclass
class LoraConfigCfg:
    r: int = 8
    alpha: int = 15
    dropout: float = 0.05
    bias: str = "none"

@dataclass
class TrainConfig:
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    logging_steps: int = 5
    save_steps: int = 500
    save_total_limit: int = 2
    bf16: str | bool = "auto"
    optim: str = "paged_adamw_8bit"
    push_to_hub: bool = False
    hub_model_id: Optional[str] = None

@dataclass
class Config:
    run_name: str = "run"
    output_dir: str = "runs/run"
    seed: int = 42
    data: DataConfig = None  # type: ignore
    model: ModelConfig = None  # type: ignore
    lora: Optional[LoraConfigCfg] = None
    train: TrainConfig = field(default_factory=TrainConfig)
    merge_adapters: bool = True
    save_merged_to: Optional[str] = None

    @staticmethod
    def load(path: str) -> "Config":
        with open(path, "r") as f:
            raw = yaml.safe_load(f)
        def to_dc(dc, d):
            return dc(**d) if d is not None else None
        return Config(
            run_name=raw.get("run_name", "run"),
            output_dir=raw.get("output_dir", "runs/run"),
            seed=raw.get("seed", 42),
            data=to_dc(DataConfig, raw.get("data")),
            model=to_dc(ModelConfig, raw.get("model")),
            lora=to_dc(LoraConfigCfg, raw.get("lora")),
            train=to_dc(TrainConfig, raw.get("train")) or TrainConfig(),
            merge_adapters=raw.get("merge_adapters", True),
            save_merged_to=raw.get("save_merged_to"),
        )
