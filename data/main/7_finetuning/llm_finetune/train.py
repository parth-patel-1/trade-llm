from __future__ import annotations
import os
import json
from typing import Optional

import typer
import torch
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig as PeftLoraConfig
from transformers import set_seed

from .config import Config
from .data import load_dataset_from_excel
from .modeling import load_model, load_tokenizer

app = typer.Typer(add_completion=False, invoke_without_command=True)

@app.callback(invoke_without_command=True)
def default(
    ctx: typer.Context,
    config: str = typer.Option(..., "--config", "-c", help="Path to YAML config"),
):
    """Default entrypoint = train."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(train, config=config)


def _formatting_func_factory(tokenizer):
    def apply_chat(ex):
        msg = [
            {"role": "user", "content": f"{ex['system']}\n{ex['user']}"},
            {"role": "assistant", "content": ex["assistant"]},
        ]
        return {
            "text": tokenizer.apply_chat_template(
                msg,
                tokenize=False,
                padding=True,
                truncation=True,
            )
        }

    return apply_chat


@app.command()
def train(
    config: str = typer.Option(..., "--config", "-c", help="Path to YAML config"),
):
    # Make sure Transformers doesn't try to import torchvision stuff you don't have
    os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")

    cfg = Config.load(config)
    set_seed(cfg.seed)

    # Tokenizer
    tokenizer = load_tokenizer(cfg.model.name_or_path)

    # Data
    ds: Dataset = load_dataset_from_excel(
        cfg.data.path,
        cfg.data.system_col,
        cfg.data.user_col,
        cfg.data.assistant_col,
    )
    if cfg.data.shuffle:
        ds = ds.shuffle(seed=cfg.seed)

    # Map to chat template -> text
    apply_chat = _formatting_func_factory(tokenizer)
    ds = ds.map(
        apply_chat,
        remove_columns=["system", "user", "assistant"],
        num_proc=cfg.data.num_proc,
    )

    # Model
    model = load_model(
        cfg.model.name_or_path,
        use_qlora=cfg.model.use_qlora,
        load_in_8bit=cfg.model.load_in_8bit,
        load_in_4bit=cfg.model.load_in_4bit,
        bnb_8bit_use_double_quant=cfg.model.bnb_8bit_use_double_quant,
        bnb_8bit_compute_dtype=cfg.model.bnb_8bit_compute_dtype,
        trust_remote_code=cfg.model.trust_remote_code,
    )

    # PEFT / LoRA
    peft_cfg = None
    if cfg.model.use_qlora and cfg.lora:
        peft_cfg = PeftLoraConfig(
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            bias=cfg.lora.bias,
            task_type="CAUSAL_LM",
        )

    # SFTConfig – make sure everything is correctly typed for Python 3.12
    if cfg.train.bf16 == "auto":
        bf16_flag = (
            torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] >= 8
        )
    else:
        bf16_flag = bool(cfg.train.bf16)

    sft_cfg = SFTConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=float(cfg.train.num_train_epochs),
        per_device_train_batch_size=int(cfg.train.per_device_train_batch_size),
        gradient_accumulation_steps=int(cfg.train.gradient_accumulation_steps),
        learning_rate=float(cfg.train.learning_rate),
        lr_scheduler_type=str(cfg.train.lr_scheduler_type),
        warmup_ratio=float(cfg.train.warmup_ratio),
        logging_steps=int(cfg.train.logging_steps),
        save_steps=int(cfg.train.save_steps),
        save_total_limit=int(cfg.train.save_total_limit),
        gradient_checkpointing=bool(cfg.model.gradient_checkpointing),
        gradient_checkpointing_kwargs={
            "use_reentrant": bool(
                getattr(cfg.model, "gradient_checkpointing_use_reentrant", False)
            )
        },
        bf16=bf16_flag,
        optim=str(cfg.train.optim),
        dataset_num_proc=int(cfg.data.num_proc),
        push_to_hub=bool(cfg.train.push_to_hub),
        hub_model_id=cfg.train.hub_model_id,
    )

    # Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=ds,
        args=sft_cfg,
        peft_config=peft_cfg,
    )

    # Train + save
    trainer.train()
    trainer.save_model()

    # Optionally merge adapters
    if cfg.merge_adapters and cfg.model.use_qlora:
        print("Merging LoRA adapters into base weights...")
        merged = trainer.model.merge_and_unload()
        target = cfg.save_merged_to or os.path.join(cfg.output_dir, "merged")
        os.makedirs(target, exist_ok=True)
        merged.save_pretrained(target, safe_serialization=True)
        tokenizer.save_pretrained(target)
        print(f"Merged model saved at: {target}")

    # Optional: push to hub
    if cfg.train.push_to_hub:
        token = os.getenv("HF_TOKEN")
        trainer.push_to_hub(token=token)

    print(
        json.dumps(
            {
                "run_name": cfg.run_name,
                "output_dir": cfg.output_dir,
            },
            indent=2,
        )
    )


@app.command()
def merge(
    run_dir: str = typer.Option(
        ..., help="Training output dir (contains adapter weights)"
    ),
    save_to: Optional[str] = typer.Option(
        None, help="Where to write merged FP16/BF16 weights"
    ),
):
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer

    model = AutoPeftModelForCausalLM.from_pretrained(run_dir)
    tok = AutoTokenizer.from_pretrained(run_dir)
    merged = model.merge_and_unload()
    target = save_to or os.path.join(run_dir, "merged")
    os.makedirs(target, exist_ok=True)
    merged.save_pretrained(target, safe_serialization=True)
    tok.save_pretrained(target)
    print(f"Merged model saved at: {target}")


@app.command()
def push(
    run_dir: str = typer.Option(
        ..., help="Dir with final (merged or adapter) model"
    ),
    repo: str = typer.Option(
        ..., help="HF Hub repo name, e.g. user/model"
    ),
):
    from huggingface_hub import upload_folder

    token = os.getenv("HF_TOKEN")
    if token is None:
        print(
            "HF_TOKEN not set. If you have already logged in globally, this may still work."
        )
    upload_folder(
        folder_path=run_dir,
        repo_id=repo,
        repo_type="model",
        token=token,
    )
    print(f"Pushed {run_dir} -> {repo}")


if __name__ == "__main__":
    app()
