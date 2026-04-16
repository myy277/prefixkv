import json
import os
from typing import Optional, Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
)


def _build_quant_kwargs(load_8bit: bool, load_4bit: bool):
    kwargs = {}
    if load_8bit:
        kwargs["load_in_8bit"] = True
    elif load_4bit:
        kwargs["load_in_4bit"] = True
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16
    return kwargs


def _is_vl_model(model_name: str) -> bool:
    model_name = model_name.lower()
    return "qwen3-vl" in model_name or "qwen2-vl" in model_name or "qwen-vl" in model_name or "vl" in model_name


def _load_model_type(model_path: str) -> str:
    cfg_path = os.path.join(model_path, "config.json")
    if not os.path.exists(cfg_path):
        return ""
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg.get("model_type", "")


def load_pretrained_qwen(
    model_path: str,
    load_8bit: bool = False,
    load_4bit: bool = False,
    device_map: str = "auto",
    device: str = "cuda",
    local_files_only: bool = False,
) -> Tuple[AutoTokenizer, Optional[AutoProcessor], torch.nn.Module, bool, int]:
    model_name = os.path.basename(model_path.rstrip("/"))
    quant_kwargs = _build_quant_kwargs(load_8bit, load_4bit)
    model_kwargs = {
        "device_map": device_map,
        "trust_remote_code": True,
        "local_files_only": local_files_only,
        "attn_implementation": "eager",
        **quant_kwargs,
    }

    if device != "cuda":
        model_kwargs["device_map"] = {"": device}

    is_vl = _is_vl_model(model_name)
    model_type = _load_model_type(model_path)

    if is_vl:
        processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        tokenizer = processor.tokenizer

        if model_type == "qwen3_vl":
            try:
                from transformers import Qwen3VLForConditionalGeneration

                model = Qwen3VLForConditionalGeneration.from_pretrained(
                    model_path,
                    low_cpu_mem_usage=True,
                    **model_kwargs,
                )
            except Exception:
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    low_cpu_mem_usage=True,
                    **model_kwargs,
                )
        elif model_type in {"qwen2_5_vl", "qwen2_vl"}:
            cls = None
            if hasattr(__import__("transformers"), "Qwen2_5_VLForConditionalGeneration"):
                from transformers import Qwen2_5_VLForConditionalGeneration

                cls = Qwen2_5_VLForConditionalGeneration
            elif hasattr(__import__("transformers"), "Qwen2VLForConditionalGeneration"):
                from transformers import Qwen2VLForConditionalGeneration

                cls = Qwen2VLForConditionalGeneration
            if cls is None:
                raise ImportError(
                    "Current transformers version does not provide Qwen2/2.5 VL classes. "
                    "Please upgrade transformers in the prefixkv environment."
                )
            model = cls.from_pretrained(
                model_path,
                low_cpu_mem_usage=True,
                **model_kwargs,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                low_cpu_mem_usage=True,
                **model_kwargs,
            )
    else:
        processor = None
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            use_fast=False,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            low_cpu_mem_usage=True,
            **model_kwargs,
        )

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    context_len = getattr(model.config, "max_position_embeddings", 32768)
    return tokenizer, processor, model, is_vl, context_len
