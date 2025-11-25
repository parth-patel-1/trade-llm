
from __future__ import annotations
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Ensure torchvision is not imported by transformers in minimal envs
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

def load_tokenizer(name_or_path: str):
    tok = AutoTokenizer.from_pretrained(name_or_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok

def load_model(
    name_or_path: str,
    use_qlora: bool = True,
    load_in_8bit: bool = True,
    load_in_4bit: bool = False,
    bnb_8bit_use_double_quant: bool = False,
    bnb_8bit_compute_dtype: str = "bfloat16",
    trust_remote_code: bool = True,
):
    quant_cfg = None
    if use_qlora:
        quant_cfg = BitsAndBytesConfig(
            load_in_8bit=load_in_8bit,
            load_in_4bit=load_in_4bit,
            bnb_8bit_use_double_quant=bnb_8bit_use_double_quant,
            bnb_8bit_compute_dtype=DTYPE_MAP.get(bnb_8bit_compute_dtype, torch.bfloat16),
        )

    model = AutoModelForCausalLM.from_pretrained(
        name_or_path,
        quantization_config=quant_cfg,
        device_map="auto",
        trust_remote_code=trust_remote_code,
    )
    return model
