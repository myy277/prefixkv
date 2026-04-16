from __future__ import annotations

from typing import Callable


def _build_mask_aligned_eager(orig_func: Callable) -> Callable:
    def _patched(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = key
        if attention_mask is not None:
            kv_len = key_states.shape[-2]
            mask_len = attention_mask.shape[-1]
            if mask_len != kv_len:
                # PrefixKV may shorten KV cache; keep attention mask width aligned.
                attention_mask = attention_mask[..., :kv_len]
        return orig_func(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            **kwargs,
        )

    setattr(_patched, "_prefixkv_qwen_patched", True)
    return _patched


def _patch_module_eager(module) -> bool:
    if module is None or not hasattr(module, "eager_attention_forward"):
        return False
    eager_fn = module.eager_attention_forward
    if getattr(eager_fn, "_prefixkv_qwen_patched", False):
        return False
    module.eager_attention_forward = _build_mask_aligned_eager(eager_fn)
    return True


def patch_qwen_attention_forward():
    patched_any = False

    try:
        from transformers.models.qwen3_vl import modeling_qwen3_vl as qwen3_vl_mod

        patched_any = _patch_module_eager(qwen3_vl_mod) or patched_any
    except Exception:
        pass

    try:
        from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as qwen25_vl_mod

        patched_any = _patch_module_eager(qwen25_vl_mod) or patched_any
    except Exception:
        pass

    try:
        from transformers.models.qwen2_vl import modeling_qwen2_vl as qwen2_vl_mod

        patched_any = _patch_module_eager(qwen2_vl_mod) or patched_any
    except Exception:
        pass

    return patched_any
