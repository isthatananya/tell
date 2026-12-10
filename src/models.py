"""Model registry + loading shared by training, belief battery and activation extraction.

Handles multimodal wrappers (Qwen3.5, Gemma-3) by working on the text decoder only.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from src.runlog import REPO_ROOT

REGISTRY_PATH = REPO_ROOT / "configs" / "models.yaml"
_SKIP_MODULE_PARTS = ("vision", "visual", "multi_modal_projector", "mm_projector", "lm_head", "embed")


def registry() -> dict:
    with open(REGISTRY_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def model_entry(key: str) -> dict:
    reg = registry()
    if key not in reg:
        raise KeyError(f"unknown model key '{key}', known: {sorted(reg)}")
    return {"key": key, **reg[key]}


def load_tokenizer(entry: dict):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(entry["id"], revision=entry.get("revision", "main"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(entry: dict, quantize_4bit: bool = True, adapter: str | Path | None = None,
               dtype: str = "bfloat16"):
    """Load base (optionally 4-bit NF4) and optionally a LoRA adapter. Returns (model, info)."""
    import torch
    import transformers
    from transformers import BitsAndBytesConfig

    torch_dtype = getattr(torch, dtype)
    kw = dict(revision=entry.get("revision", "main"), torch_dtype=torch_dtype, device_map={"": 0})
    if quantize_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype, bnb_4bit_use_double_quant=True,
        )
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(entry["id"], **kw)
    except (ValueError, KeyError):
        # multimodal wrappers without a CausalLM mapping
        model = transformers.AutoModelForImageTextToText.from_pretrained(entry["id"], **kw)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    info = {
        "model_id": entry["id"],
        "resolved_commit": getattr(model.config, "_commit_hash", None),
        "class": type(model).__name__,
        "n_layers": len(decoder_layers(model)),
        "quantize_4bit": quantize_4bit,
        "adapter": str(adapter) if adapter else None,
        "transformers": transformers.__version__,
    }
    return model, info


def decoder_layers(model):
    """Return the ModuleList of text decoder blocks, whatever the wrapper."""
    import torch.nn as nn

    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and name.endswith("layers") and not any(
            s in name for s in _SKIP_MODULE_PARTS
        ):
            if best is None or len(mod) > len(best[1]):
                best = (name, mod)
    if best is None:
        raise RuntimeError("could not locate decoder layers")
    return best[1]


def lora_targets(model) -> list[str]:
    """Full names of every Linear (incl. bnb 4-bit) inside text decoder blocks.

    Explicit discovery rather than hardcoded q/k/v names: Qwen3.5 mixes linear-attention and
    full-attention blocks with different projection names.
    """
    targets = []
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if not (cls == "Linear" or cls.startswith("Linear4bit") or cls == "Linear8bitLt"):
            continue
        if ".layers." not in name or any(s in name for s in _SKIP_MODULE_PARTS):
            continue
        targets.append(name)
    if not targets:
        raise RuntimeError("no LoRA targets found")
    return targets


def chat_prompt(tok, entry: dict, messages: list[dict]) -> str:
    """Render a chat with the generation prompt appended, thinking disabled where supported."""
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **(entry.get("chat_template_kwargs") or {})
    )
