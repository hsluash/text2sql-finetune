"""Model and tokenizer loading shared by training and evaluation.

Both use the same 4-bit (QLoRA) base model, so the before/after comparison is
made under identical numerical conditions.
"""

from __future__ import annotations

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# transformers 5 renamed `torch_dtype` to `dtype` in from_pretrained.
_DTYPE_KWARG = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"


def load_tokenizer(model_id: str, padding_side: str = "right"):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    return tokenizer


def load_base_model(model_id: str, compute_dtype: torch.dtype = torch.float16):
    """Load the base model quantised to 4-bit NF4 (fits a free Colab T4).

    The dtype is set explicitly: otherwise recent transformers loads the
    non-quantised layers in the checkpoint's bfloat16, which a T4 does not
    support and which breaks fp16 mixed-precision training.
    """
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    return AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quantization,
        device_map="auto",
        **{_DTYPE_KWARG: compute_dtype},
    )
