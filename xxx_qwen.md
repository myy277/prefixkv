# Qwen Migration (No Changes to Existing Files)

## Goal
Run a Qwen-based path in parallel with the original LLaVA path, without modifying existing files.

## Created Qwen Files

1. `eval_ppl_qwen.py`
- Qwen-specific PPL runner.
- Supports both Qwen text models and Qwen2-VL style models.
- Integrates PrefixKV via `PrefixKVQwen`.

2. `builder_qwen.py`
- Qwen model loader wrapper.
- Handles quantization flags (`--load-8bit`, `--load-4bit`).
- Loads `Qwen2VLForConditionalGeneration` when model looks like VL.

3. `patch_attention_forward_qwen.py`
- Qwen patch entrypoint kept for compatibility with the original flow.
- Current implementation is a safe no-op (no forced monkey patch).

4. `prefixkv_qwen.py`
- PrefixKV implementation adapted for Qwen path.
- Adds cache conversion for newer Transformers cache objects.
- Falls back to constant per-layer ratio if conf file is absent.

5. `confs/prefixkv_Qwen2.5-VL-7B-Instruct_0.2.json`
- Initial per-layer ratio profile for 32-layer Qwen2.5-VL-7B.

## Reference Mapping (Old -> New)

- `eval_ppl.py` -> `eval_ppl_qwen.py`
- `llava/model/builder.py` -> `builder_qwen.py`
- `patch_attention_forward.py` -> `patch_attention_forward_qwen.py`
- `prefixkv.py` -> `prefixkv_qwen.py`

## Run Output Location

Qwen run logs are written to:

`logs/<exp-name>/<method>/<ratio>/<timestamp>.txt`

## Minimal Run Command

Use this after preparing Qwen model and MM-Vet data.

```bash
accelerate launch --num_processes 1 eval_ppl_qwen.py \
  --model-path ./models/Qwen2.5-VL-7B-Instruct \
  --data-path ./data/mm-vet/mm-vet.json \
  --image-path ./data/mm-vet/images \
  --method prefixkv \
  --ratio 0.2 \
  --start-size 1 \
  --recent-size 2047 \
  --eval-samples 1 \
  --exp-name qwen2.5-vl-7b-mmvet-smoke
```

## Notes

- Keep the original LLaVA pipeline unchanged for baseline comparison.
- If your environment is offline, make sure Qwen and vision dependencies are fully cached locally first.
