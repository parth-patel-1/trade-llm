
# LLM Finetuning (SFT / QLoRA)

A clean, config-driven repo to fine-tune chat LLMs (e.g., `mistralai/Mistral-7B-Instruct-v0.3`) using TRL's `SFTTrainer`.
Supports QLoRA or full-precision, a simple YAML config, and a `typer` CLI.

## Features
- YAML config for hyperparams and model settings
- QLoRA or full-precision (switch in config)
- Excel dataset loader (`.xlsx`) with chat-template formatting
- Commands to train, merge LoRA adapters, and push to Hugging Face Hub

## Quickstart

```bash
pip install -r requirements.txt
# Optional: login for HF Hub pushes (or set HF_TOKEN)
huggingface-cli login
# Train
python -m llm_finetune.train --config configs/mistral_qlora.yaml
```

### CUDA wheels
If you need a specific CUDA build (e.g., cu121), install torch from the PyTorch index first:
```bash
bash scripts/install_torch_cuda121.sh
```

### Dataset
Place your `finetuning_dataset.xlsx` in the repo root (or change `configs/mistral_qlora.yaml`).
Your Excel must include columns: `system_prompt`, `user`, `assistant`.

## Project structure
```
.
├── configs/
│   ├── mistral_qlora.yaml
│   └── mistral_full_precision.yaml
├── llm_finetune/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── modeling.py
│   └── train.py
├── scripts/
│   └── install_torch_cuda121.sh
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

