import argparse
import ast
import datetime
import json
import os
import re
import time
from io import BytesIO

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.nn import CrossEntropyLoss
from tqdm import tqdm

from builder_qwen import load_pretrained_qwen
from patch_attention_forward_qwen import patch_qwen_attention_forward
from prefixkv_qwen import PrefixKVQwen, normalize_model_name


def load_mmmu_rows(parquet_path, limit=30):
    table = pq.read_table(parquet_path)
    rows = []
    n = min(limit, table.num_rows) if limit > 0 else table.num_rows
    cols = table.column_names
    for i in range(n):
        row = {c: table[c][i].as_py() for c in cols}
        rows.append(row)
    return rows


def first_image_from_row(row, max_image_size=768):
    for i in range(1, 8):
        key = f"image_{i}"
        val = row.get(key)
        if val is None:
            continue
        if isinstance(val, dict) and val.get("bytes") is not None:
            img = Image.open(BytesIO(val["bytes"])).convert("RGB")
            if max_image_size and max(img.size) > max_image_size:
                w, h = img.size
                scale = float(max_image_size) / float(max(w, h))
                img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
            return img
    return None


def build_prompt(question, options):
    return build_prompt_by_type(question=question, options=options, question_type="multiple-choice")[0]


def normalize_options(options):
    if options is None:
        return []
    if isinstance(options, list):
        return [str(x) for x in options]
    if isinstance(options, tuple):
        return [str(x) for x in list(options)]
    if isinstance(options, str):
        s = options.strip()
        if not s:
            return []
        # Some parquet readers return options as a string like "['A', 'B', 'C', 'D']".
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)):
                return [str(x) for x in parsed]
        except Exception:
            pass
        return [s]
    return [str(options)]


def build_prompt_by_type(question, options, question_type, prompt_style="strict"):
    qtype = (question_type or "").strip().lower()
    labels = ["A", "B", "C", "D", "E", "F"]
    options = normalize_options(options)
    use_mcq = (qtype == "multiple-choice") or (options is not None and len(options) >= 2)

    if use_mcq:
        opt_lines = []
        for idx, opt in enumerate(options or []):
            if idx >= len(labels):
                break
            opt_lines.append(f"{labels[idx]}. {opt}")
        options_text = "\n".join(opt_lines)
        if prompt_style == "strict":
            prompt = (
                "You are a careful expert reasoner for visual multiple-choice questions.\n"
                "Think step by step.\n"
                "The final answer MUST be in XML tag format: <answer>X</answer>, where X is one of A,B,C,D,E,F.\n"
                "Do not output anything after </answer>.\n\n"
                f"Question:\n{question}\n\n"
                f"Options:\n{options_text}\n"
            )
        else:
            prompt = (
                "You are solving a multiple-choice question.\n"
                "Return only one uppercase option letter (A/B/C/D/E/F).\n\n"
                f"Question:\n{question}\n\n"
                f"Options:\n{options_text}\n"
            )
        return prompt, "mcq"

    if prompt_style == "strict":
        prompt = (
            "You are solving a short-answer question.\n"
            "Think briefly and provide the final answer clearly.\n"
            "The final answer MUST be in XML tag format: <answer>YOUR_ANSWER</answer>.\n"
            "Do not output anything after </answer>.\n\n"
            f"Question:\n{question}\n"
        )
    else:
        prompt = (
            "You are solving a short-answer question.\n"
            "Return only the final answer.\n\n"
            f"Question:\n{question}\n"
        )
    return prompt, "open"


def build_model_inputs(processor, prompt, image, device):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = processor(text=[chat_text], images=[image], return_tensors="pt")
    return {k: v.to(device) for k, v in model_inputs.items()}


def build_model_inputs_with_assistant_prefix(processor, prompt, image, assistant_prefix, device):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if assistant_prefix:
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": assistant_prefix}],
            }
        )
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    model_inputs = processor(text=[chat_text], images=[image], return_tensors="pt")
    return {k: v.to(device) for k, v in model_inputs.items()}


def extract_choice_letter(text):
    if not text:
        return None
    t = text.upper().strip()
    patterns = [
        r"FINAL\s*ANSWER\s*[:：]?\s*([A-F])",
        r"ANSWER\s*[:：]?\s*([A-F])",
        r"OPTION\s*([A-F])",
        r"\(([A-F])\)",
        r"\b([A-F])\b",
    ]
    for pat in patterns:
        m = re.findall(pat, t)
        if m:
            return m[-1]
    return None


def extract_answer_tag_text(text):
    if not text:
        return ""
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", str(text), flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return ""
    return m.group(1).strip()


def normalize_text(s):
    if s is None:
        return ""
    s = str(s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def try_parse_number(s):
    if s is None:
        return None
    t = str(s).strip().replace(",", "")
    m = re.search(r"[-+]?\d*\.?\d+", t)
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:
        return None


def extract_open_answer(text):
    if not text:
        return ""
    t = str(text).strip()
    tagged = extract_answer_tag_text(t)
    if tagged:
        return tagged
    # Prefer the segment after "Final Answer:" when available.
    m = re.search(r"final\s*answer\s*[:：]\s*(.*)", t, flags=re.IGNORECASE | re.DOTALL)
    if m:
        t = m.group(1).strip()
    # Keep only the first non-empty line for stable matching.
    for line in t.splitlines():
        line = line.strip()
        if line:
            return line
    return t


def split_think_and_answer(text):
    if not text:
        return "", ""

    s = str(text)
    think_match = re.search(r"<think>(.*?)</think>", s, flags=re.IGNORECASE | re.DOTALL)
    answer_tag = extract_answer_tag_text(s)
    if think_match:
        think_text = think_match.group(1).strip()
        if answer_tag:
            return think_text, answer_tag
        answer_fallback = re.sub(r"<think>.*?</think>", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
        return think_text, answer_fallback

    if answer_tag:
        return "", answer_tag

    final_match = re.search(r"final\s*answer\s*[:：]", s, flags=re.IGNORECASE)
    if final_match:
        pos = final_match.start()
        think_text = s[:pos].strip()
        answer_text = s[final_match.end():].strip()
        return think_text, answer_text
    return "", s.strip()


def extract_assistant_prefix_before_answer(raw_output):
    if not raw_output:
        return ""

    s = str(raw_output)
    answer_tag_match = re.search(r"<answer>\s*.*?\s*</answer>", s, flags=re.IGNORECASE | re.DOTALL)
    if answer_tag_match:
        return s[: answer_tag_match.start()].rstrip()

    final_match = re.search(r"final\s*answer\s*[:：]", s, flags=re.IGNORECASE)
    if final_match:
        return s[: final_match.end()].rstrip()

    return s.rstrip()


def format_gold_answer_for_prompt(gold_answer, prompt_mode, prompt_style):
    gold_text = str(gold_answer).strip()
    if prompt_style == "strict":
        return f"<answer>{gold_text}</answer>"
    return gold_text


def judge_correct(pred, gold, mode):
    if mode == "mcq":
        return (pred is not None) and (str(pred).strip().upper() == str(gold).strip().upper())

    pred_n = normalize_text(pred)
    gold_n = normalize_text(gold)
    if pred_n == gold_n:
        return True

    pred_v = try_parse_number(pred_n)
    gold_v = try_parse_number(gold_n)
    if pred_v is not None and gold_v is not None:
        return abs(pred_v - gold_v) <= 1e-3
    return False


def manual_generate(
    model,
    model_inputs,
    tokenizer,
    kv_cache,
    max_new_tokens=32,
    eos_token_id=None,
    progress_every=0,
    progress_cb=None,
    stop_on_answer_pattern=False,
    answer_pattern_check_every=64,
):
    past_key_values = None
    attentions = None
    num_of_token = 0
    generated = []
    decoded_cache = ""
    last_input_ids = None

    for _ in range(max_new_tokens):
        with torch.no_grad():
            if past_key_values is None:
                outputs = model(
                    **model_inputs,
                    use_cache=True,
                    output_attentions=(kv_cache is not None),
                )
            else:
                outputs = model(
                    input_ids=last_input_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_attentions=(kv_cache is not None),
                )

            logits = outputs.logits
            num_of_token += logits.shape[1]
            past_key_values = outputs.past_key_values
            attentions = outputs.attentions if kv_cache is not None else None

            if kv_cache is not None:
                past_key_values = kv_cache(past_key_values, num_of_token, attentions)

            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            token_id = int(next_token.item())
            generated.append(token_id)
            last_input_ids = next_token

            if progress_every and progress_every > 0 and len(generated) % progress_every == 0:
                if progress_cb is not None:
                    progress_cb(len(generated), max_new_tokens)

            if stop_on_answer_pattern and answer_pattern_check_every > 0 and len(generated) % answer_pattern_check_every == 0:
                decoded_cache = tokenizer.decode(generated, skip_special_tokens=True)
                if re.search(
                    r"</answer>|<answer>|final\s*answer\s*[:：]|answer\s+is\s+[A-Fa-f]",
                    decoded_cache,
                    flags=re.IGNORECASE,
                ):
                    break

            if eos_token_id is not None and token_id == eos_token_id:
                break

    text = decoded_cache if decoded_cache else tokenizer.decode(generated, skip_special_tokens=True)
    return text, generated


def profile_calibrate_once(model, model_inputs, kv_cache):
    # Original PrefixKV-style profiling: one prefill forward to collect attentions,
    # then let PrefixKV internally run threshold binary search and derive layer ratios.
    with torch.no_grad():
        outputs = model(
            **model_inputs,
            use_cache=True,
            output_attentions=True,
        )
    num_of_token = outputs.logits.shape[1]
    _ = kv_cache(outputs.past_key_values, num_of_token, outputs.attentions)


def teacher_forced_sequence_stats(model, model_inputs, tokenizer, target_text, kv_cache):
    loss_fn = CrossEntropyLoss(reduction="none")
    target_ids = tokenizer.encode(target_text, add_special_tokens=False, return_tensors="pt").to(model.device)
    if target_ids.shape[-1] == 0:
        return None

    current_nll = []
    past_key_values = None
    num_of_token = 0

    for idx in range(target_ids.shape[-1]):
        with torch.no_grad():
            if past_key_values is None:
                outputs = model(
                    **model_inputs,
                    use_cache=True,
                    output_attentions=(kv_cache is not None),
                )
            else:
                cur_input_ids = target_ids[:, idx - 1 : idx]
                outputs = model(
                    input_ids=cur_input_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_attentions=(kv_cache is not None),
                )

            logits = outputs.logits
            num_of_token += logits.shape[1]
            past_key_values = outputs.past_key_values
            attentions = outputs.attentions if kv_cache is not None else None

            next_logits = logits[:, -1, :]
            label = target_ids[:, idx].to(next_logits.device)
            nll = loss_fn(next_logits, label)
            current_nll.append(nll.cpu())

            if kv_cache is not None:
                past_key_values = kv_cache(past_key_values, num_of_token, attentions)

    nll_tensor = torch.stack(current_nll).float().squeeze(-1)
    mean_nll = float(nll_tensor.mean().item())
    total_nll = float(nll_tensor.sum().item())
    return {
        "target_text": target_text,
        "token_count": int(target_ids.shape[-1]),
        "mean_nll": mean_nll,
        "total_nll": total_nll,
        "ppl": float(torch.exp(torch.tensor(mean_nll)).item()),
    }


def teacher_forced_sequence_stats_after_prefix(
    model,
    model_inputs,
    tokenizer,
    prefix_text,
    target_text,
    kv_cache,
    topk_n=0,
):
    loss_fn = CrossEntropyLoss(reduction="none")
    prefix_text = "" if prefix_text is None else str(prefix_text)
    target_ids = tokenizer.encode(target_text, add_special_tokens=False, return_tensors="pt").to(model.device)
    if target_ids.shape[-1] == 0:
        return None

    prefix_ids = None
    if prefix_text:
        prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False, return_tensors="pt").to(model.device)
        if prefix_ids.shape[-1] == 0:
            prefix_ids = None

    current_nll = []
    token_topk = []
    num_of_token = 0

    with torch.no_grad():
        outputs = model(
            **model_inputs,
            use_cache=True,
            output_attentions=(kv_cache is not None),
        )
        num_of_token += outputs.logits.shape[1]
        past_key_values = outputs.past_key_values
        attentions = outputs.attentions if kv_cache is not None else None

        if kv_cache is not None:
            past_key_values = kv_cache(past_key_values, num_of_token, attentions)

        next_logits = outputs.logits[:, -1, :]

        if prefix_ids is not None:
            for idx in range(prefix_ids.shape[-1]):
                prefix_token = prefix_ids[:, idx : idx + 1]
                outputs = model(
                    input_ids=prefix_token,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_attentions=(kv_cache is not None),
                )
                num_of_token += outputs.logits.shape[1]
                past_key_values = outputs.past_key_values
                attentions = outputs.attentions if kv_cache is not None else None
                if kv_cache is not None:
                    past_key_values = kv_cache(past_key_values, num_of_token, attentions)
                next_logits = outputs.logits[:, -1, :]

        for idx in range(target_ids.shape[-1]):
            label = target_ids[:, idx].to(next_logits.device)
            nll = loss_fn(next_logits, label)
            current_nll.append(nll.cpu())

            if topk_n and topk_n > 0:
                probs = torch.softmax(next_logits, dim=-1)
                label_prob = float(probs[0, label.item()].detach().cpu().item())
                topk_probs, topk_ids = torch.topk(probs, k=min(topk_n, probs.shape[-1]), dim=-1)

                top_items = []
                for tid, p in zip(topk_ids[0].tolist(), topk_probs[0].tolist()):
                    tok = tokenizer.decode([int(tid)], skip_special_tokens=False)
                    top_items.append(
                        {
                            "token_id": int(tid),
                            "token": tok,
                            "prob": float(p),
                        }
                    )

                teacher_tok = tokenizer.decode([int(label.item())], skip_special_tokens=False)
                token_topk.append(
                    {
                        "position": int(idx),
                        "teacher_token_id": int(label.item()),
                        "teacher_token": teacher_tok,
                        "teacher_prob": label_prob,
                        "topk": top_items,
                    }
                )

            if idx == target_ids.shape[-1] - 1:
                break

            cur_input_ids = target_ids[:, idx : idx + 1]
            outputs = model(
                input_ids=cur_input_ids,
                past_key_values=past_key_values,
                use_cache=True,
                output_attentions=(kv_cache is not None),
            )
            num_of_token += outputs.logits.shape[1]
            past_key_values = outputs.past_key_values
            attentions = outputs.attentions if kv_cache is not None else None
            if kv_cache is not None:
                past_key_values = kv_cache(past_key_values, num_of_token, attentions)
            next_logits = outputs.logits[:, -1, :]

    nll_tensor = torch.stack(current_nll).float().squeeze(-1)
    mean_nll = float(nll_tensor.mean().item())
    total_nll = float(nll_tensor.sum().item())
    return {
        "target_text": target_text,
        "token_count": int(target_ids.shape[-1]),
        "mean_nll": mean_nll,
        "total_nll": total_nll,
        "ppl": float(torch.exp(torch.tensor(mean_nll)).item()),
        "token_topk": token_topk,
    }


def build_kv_cache(args, ratio, layer_num):
    if args.method != "prefixkv":
        return None
    kv_profile_flag = args.profile or args.online_profile
    return PrefixKVQwen(
        model_name=os.path.basename(args.model_path.rstrip("/")),
        start_size=args.start_size,
        recent_size=args.recent_size,
        k_seq_dim=2,
        v_seq_dim=2,
        ratio=ratio,
        layer_num=layer_num,
        profile=kv_profile_flag,
        decode_compress=False,
    )


def score_answer_only(
    args,
    ratio,
    layer_num,
    model,
    processor,
    tokenizer,
    image,
    prompt,
    prompt_mode,
    raw_output,
    options,
    gold_answer,
):
    assistant_prefix = extract_assistant_prefix_before_answer(raw_output)
    scoring_inputs = build_model_inputs(processor, prompt, image, model.device)

    standard_target = format_gold_answer_for_prompt(
        gold_answer=gold_answer,
        prompt_mode=prompt_mode,
        prompt_style=args.prompt_style,
    )
    standard_stats = teacher_forced_sequence_stats_after_prefix(
        model=model,
        model_inputs=scoring_inputs,
        tokenizer=tokenizer,
        prefix_text=assistant_prefix,
        target_text=standard_target,
        kv_cache=build_kv_cache(args, ratio, layer_num),
        topk_n=args.dump_topk,
    )

    result = {
        "assistant_prefix": assistant_prefix,
        "standard_ppl": None if standard_stats is None else standard_stats["ppl"],
        "standard_mean_nll": None if standard_stats is None else standard_stats["mean_nll"],
        "standard_total_nll": None if standard_stats is None else standard_stats["total_nll"],
        "standard_token_topk": None if standard_stats is None else standard_stats.get("token_topk"),
        "optimized_ppl": None,
        "choice_ppl": None,
        "gold_choice_prob": None,
        "pred_choice": None,
        "pred_choice_prob": None,
        "choice_probs": None,
    }
    return result


def run_for_ratio(args, ratio, model, tokenizer, processor, rows, out_dir):
    layer_num = getattr(model.config, "num_hidden_layers", None)
    if layer_num is None and hasattr(model.config, "text_config"):
        layer_num = getattr(model.config.text_config, "num_hidden_layers", 32)
    if layer_num is None:
        layer_num = 32

    details = []
    correct = 0
    total = 0
    standard_ppls = []
    optimized_ppls = []
    gold_choice_probs = []
    sample_secs = []
    generation_secs = []
    scoring_secs = []
    profile_ratios = []
    ratio_log_path = os.path.join(out_dir, f"ratio_{ratio:.1f}.log")

    def log_line(message):
        print(message, flush=True)
        with open(ratio_log_path, "a", encoding="utf-8") as log_f:
            log_f.write(message + "\n")

    total_rows = len(rows)
    mode = "offline-profile" if args.profile else ("online-profile" if args.online_profile else "conf-replay")
    log_line(f"[INFO] ratio={ratio:.1f} start, samples={total_rows}, mode={mode}")

    for idx, row in enumerate(tqdm(rows, desc=f"ratio={ratio}", dynamic_ncols=True, mininterval=1.0), start=1):
        sample_start = time.perf_counter()
        qid = row.get("id", "")
        question = row.get("question", "")
        question_type = row.get("question_type", "")
        options = row.get("options", []) or []
        gold = str(row.get("answer", "")).strip().upper()
        image = first_image_from_row(row, max_image_size=args.max_image_size)

        if image is None or not question or not options:
            continue

        prompt, prompt_mode = build_prompt_by_type(
            question=question,
            options=options,
            question_type=question_type,
            prompt_style=args.prompt_style,
        )
        model_inputs = build_model_inputs(processor, prompt, image, model.device)

        emit_stage = args.stage_every > 0 and (idx % args.stage_every == 0 or idx == 1 or idx == total_rows)

        kv_cache = None
        if args.method == "prefixkv":
            kv_profile_flag = args.profile or args.online_profile
            kv_cache = PrefixKVQwen(
                model_name=os.path.basename(args.model_path.rstrip("/")),
                start_size=args.start_size,
                recent_size=args.recent_size,
                k_seq_dim=2,
                v_seq_dim=2,
                ratio=ratio,
                layer_num=layer_num,
                profile=kv_profile_flag,
            )

        if args.profile and kv_cache is not None:
            if emit_stage:
                log_line(
                    f"[STAGE] ratio={ratio:.1f} sample={idx}/{total_rows} profile-bisect start",
                )
            profile_calibrate_once(
                model=model,
                model_inputs=model_inputs,
                kv_cache=kv_cache,
            )
            if emit_stage:
                log_line(
                    f"[STAGE] ratio={ratio:.1f} sample={idx}/{total_rows} profile-bisect done",
                )
            if hasattr(kv_cache, "ratios"):
                profile_ratios.append(np.asarray(kv_cache.ratios, dtype=np.float32))
            total += 1
            if args.progress_every > 0 and (idx % args.progress_every == 0 or idx == total_rows):
                log_line(
                    f"[PROFILE] ratio={ratio:.1f} {idx}/{total_rows} calibrated",
                )
            continue

        if emit_stage:
            log_line(
                f"[STAGE] ratio={ratio:.1f} sample={idx}/{total_rows} generation start max_new_tokens={args.max_new_tokens}",
            )

        generation_start = time.perf_counter()
        raw_output, _ = manual_generate(
            model=model,
            model_inputs=model_inputs,
            tokenizer=tokenizer,
            kv_cache=kv_cache,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            progress_every=args.generation_progress_every,
            progress_cb=(
                (lambda cur, total, r=ratio, i=idx, n=total_rows: log_line(
                    f"[GEN_PROGRESS] ratio={r:.1f} sample={i}/{n} generated={cur}/{total}"
                ))
                if args.generation_progress_every > 0
                else None
            ),
            stop_on_answer_pattern=args.stop_on_answer_pattern,
            answer_pattern_check_every=args.answer_pattern_check_every,
        )
        generation_sec = time.perf_counter() - generation_start

        if emit_stage:
            log_line(
                f"[STAGE] ratio={ratio:.1f} sample={idx}/{total_rows} generation done chars={len(raw_output)} gen_sec={generation_sec:.3f}",
            )

        think_text, answer_span = split_think_and_answer(raw_output)
        if prompt_mode == "mcq":
            pred = extract_choice_letter(answer_span)
            if pred is None:
                pred = extract_choice_letter(raw_output)
        else:
            pred = extract_open_answer(answer_span)

        if emit_stage:
            log_line(
                f"[STAGE] ratio={ratio:.1f} sample={idx}/{total_rows} answer_scoring start",
            )

        scoring_start = time.perf_counter()
        scoring = score_answer_only(
            args=args,
            ratio=ratio,
            layer_num=layer_num,
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            image=image,
            prompt=prompt,
            prompt_mode=prompt_mode,
            raw_output=raw_output,
            options=options,
            gold_answer=gold,
        )
        scoring_sec = time.perf_counter() - scoring_start

        if emit_stage:
            log_line(
                f"[STAGE] ratio={ratio:.1f} sample={idx}/{total_rows} answer_scoring done score_sec={scoring_sec:.3f} standard_ppl={scoring['standard_ppl']} optimized_ppl={scoring['optimized_ppl']}",
            )

        pred_source = "generation"

        is_correct = judge_correct(pred=pred, gold=gold, mode=prompt_mode)
        total += 1
        correct += int(is_correct)
        if scoring["standard_ppl"] is not None:
            standard_ppls.append(scoring["standard_ppl"])

        sample_elapsed_sec = time.perf_counter() - sample_start
        sample_secs.append(sample_elapsed_sec)
        generation_secs.append(generation_sec)
        scoring_secs.append(scoring_sec)

        details.append(
            {
                "id": qid,
                "question": question,
                "question_type": question_type,
                "prompt_mode": prompt_mode,
                "original_prompt": prompt,
                "prompt": prompt,
                "options": options,
                "gold_answer": gold,
                "original_output": raw_output,
                "raw_output": raw_output,
                "think": think_text,
                "answer_span": answer_span,
                "assistant_prefix": scoring["assistant_prefix"],
                "pred_answer": pred,
                "pred_source": pred_source,
                "correct": is_correct,
                "standard_ppl": scoring["standard_ppl"],
                "optimized_ppl": scoring["optimized_ppl"],
                "choice_ppl": scoring["choice_ppl"],
                "gold_choice_prob": scoring["gold_choice_prob"],
                "pred_choice": scoring["pred_choice"],
                "pred_choice_prob": scoring["pred_choice_prob"],
                "choice_probs": scoring["choice_probs"],
                "standard_token_topk": scoring["standard_token_topk"],
                "timing": {
                    "sample_sec": sample_elapsed_sec,
                    "generation_sec": generation_sec,
                    "scoring_sec": scoring_sec,
                },
            }
        )

        log_line(
            f"[TIME] ratio={ratio:.1f} sample={idx}/{total_rows} id={qid} total_sec={sample_elapsed_sec:.3f} gen_sec={generation_sec:.3f} score_sec={scoring_sec:.3f}"
        )

        if args.print_samples:
            def _clip(txt):
                t = "" if txt is None else str(txt)
                if args.print_max_chars > 0 and len(t) > args.print_max_chars:
                    return t[: args.print_max_chars] + " ...[truncated]"
                return t

            log_line("=" * 80)
            log_line(f"[SAMPLE] ratio={ratio:.1f} idx={idx}/{total_rows} id={qid}")
            log_line(f"[QUESTION]\n{_clip(question)}")
            log_line(f"[PROMPT]\n{_clip(prompt)}")
            log_line(f"[RAW_OUTPUT]\n{_clip(raw_output)}")
            log_line(f"[THINK]\n{_clip(think_text)}")
            log_line(f"[ANSWER_SPAN]\n{_clip(answer_span)}")
            log_line(f"[PRED] {pred} | [SOURCE] {pred_source} | [GOLD] {gold} | [CORRECT] {is_correct}")
            log_line(f"[STANDARD_PPL] {scoring['standard_ppl']}")
            if scoring.get("standard_token_topk"):
                preview = scoring["standard_token_topk"][: min(6, len(scoring["standard_token_topk"]))]
                log_line(f"[TEACHER_TOPK_PREVIEW] {json.dumps(preview, ensure_ascii=False)}")

        if args.progress_every > 0 and (idx % args.progress_every == 0 or idx == total_rows):
            acc_so_far = (correct / total) if total > 0 else 0.0
            log_line(
                f"[PROGRESS] ratio={ratio:.1f} {idx}/{total_rows} processed, "
                f"valid={total}, acc_so_far={acc_so_far:.4f}",
            )

    acc = (correct / total) if total > 0 else 0.0
    mean_standard_ppl = sum(standard_ppls) / len(standard_ppls) if standard_ppls else None
    mean_optimized_ppl = None
    mean_gold_choice_prob = None
    mean_sample_sec = sum(sample_secs) / len(sample_secs) if sample_secs else None
    mean_generation_sec = sum(generation_secs) / len(generation_secs) if generation_secs else None
    mean_scoring_sec = sum(scoring_secs) / len(scoring_secs) if scoring_secs else None
    profile_layer_ratios = None
    if profile_ratios:
        profile_layer_ratios = np.stack(profile_ratios, axis=0).mean(axis=0).tolist()

    return {
        "ratio": ratio,
        "total": total,
        "correct": correct,
        "acc": acc,
        "mean_standard_ppl": mean_standard_ppl,
        "mean_optimized_ppl": mean_optimized_ppl,
        "mean_gold_choice_prob": mean_gold_choice_prob,
        "mean_sample_sec": mean_sample_sec,
        "mean_generation_sec": mean_generation_sec,
        "mean_output_sec": mean_generation_sec,
        "mean_scoring_sec": mean_scoring_sec,
        "profile_layer_ratios": profile_layer_ratios,
        "ratio_log_path": ratio_log_path,
        "details": details,
    }


def main(args):
    if args.method == "prefixkv":
        patch_qwen_attention_forward()

    print("[STAGE] load rows start", flush=True)
    ratios = [float(x.strip()) for x in args.ratios.split(",") if x.strip()]
    rows = load_mmmu_rows(args.data_path, limit=args.eval_samples)
    print(f"[STAGE] load rows done count={len(rows)}", flush=True)

    load_start = datetime.datetime.now()
    print("[STAGE] model load start", flush=True)

    tokenizer, processor, model, is_vl, _ = load_pretrained_qwen(
        model_path=args.model_path,
        load_8bit=args.load_8bit,
        load_4bit=args.load_4bit,
        device=args.device,
        device_map="auto",
        local_files_only=args.local_files_only,
    )
    model.eval()
    load_sec = (datetime.datetime.now() - load_start).total_seconds()
    print(f"[STAGE] model load done elapsed_sec={load_sec:.1f}", flush=True)

    if not is_vl:
        raise RuntimeError("Selected model is not a VL model. Please use a Qwen-VL checkpoint.")

    ts = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    out_dir = os.path.join("logs", args.exp_name, args.method, ts)
    os.makedirs(out_dir, exist_ok=True)

    all_summary = []
    for ratio in ratios:
        ret = run_for_ratio(args, ratio, model, tokenizer, processor, rows, out_dir)

        if args.profile and args.method == "prefixkv" and ret["profile_layer_ratios"] is not None:
            os.makedirs("confs", exist_ok=True)
            model_tag = normalize_model_name(os.path.basename(args.model_path.rstrip("/")))
            conf_path = os.path.join("confs", f"prefixkv_{model_tag}_{str(ratio)}.json")
            with open(conf_path, "w", encoding="utf-8") as f:
                json.dump(ret["profile_layer_ratios"], f)
            print(f"Saved profile conf: {conf_path}")

        detail_path = os.path.join(out_dir, f"ratio_{ratio:.1f}_details.jsonl")
        with open(detail_path, "w", encoding="utf-8") as f:
            for row in ret["details"]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        summary = {
            "ratio": ret["ratio"],
            "total": ret["total"],
            "correct": ret["correct"],
            "acc": ret["acc"],
            "mean_standard_ppl": ret["mean_standard_ppl"],
            "mean_optimized_ppl": ret["mean_optimized_ppl"],
            "mean_gold_choice_prob": ret["mean_gold_choice_prob"],
            "mean_sample_sec": ret["mean_sample_sec"],
            "mean_generation_sec": ret["mean_generation_sec"],
            "mean_output_sec": ret["mean_output_sec"],
            "mean_scoring_sec": ret["mean_scoring_sec"],
            "ratio_log_file": ret["ratio_log_path"],
            "detail_file": detail_path,
        }
        all_summary.append(summary)

    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "args": vars(args),
                "ratios": ratios,
                "results": all_summary,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    tsv_path = os.path.join(out_dir, "summary.tsv")
    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write("ratio\ttotal\tcorrect\tacc\tmean_standard_ppl\tmean_optimized_ppl\tmean_gold_choice_prob\tmean_sample_sec\tmean_generation_sec\tmean_output_sec\tmean_scoring_sec\tratio_log_file\tdetail_file\n")
        for s in all_summary:
            standard_ppl_str = "" if s["mean_standard_ppl"] is None else f"{s['mean_standard_ppl']:.6f}"
            optimized_ppl_str = "" if s["mean_optimized_ppl"] is None else f"{s['mean_optimized_ppl']:.6f}"
            gold_prob_str = "" if s["mean_gold_choice_prob"] is None else f"{s['mean_gold_choice_prob']:.6f}"
            sample_sec_str = "" if s["mean_sample_sec"] is None else f"{s['mean_sample_sec']:.6f}"
            generation_sec_str = "" if s["mean_generation_sec"] is None else f"{s['mean_generation_sec']:.6f}"
            output_sec_str = "" if s["mean_output_sec"] is None else f"{s['mean_output_sec']:.6f}"
            scoring_sec_str = "" if s["mean_scoring_sec"] is None else f"{s['mean_scoring_sec']:.6f}"
            f.write(
                f"{s['ratio']:.1f}\t{s['total']}\t{s['correct']}\t{s['acc']:.6f}\t"
                f"{standard_ppl_str}\t{optimized_ppl_str}\t{gold_prob_str}\t{sample_sec_str}\t{generation_sec_str}\t{output_sec_str}\t{scoring_sec_str}\t{s['ratio_log_file']}\t{s['detail_file']}\n"
            )

    print(f"Saved summary: {summary_path}")
    print(f"Saved table:   {tsv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="./models/Qwen3-VL-4B-Thinking")
    parser.add_argument("--data-path", type=str, default="./data/mmmu/Finance/validation-00000-of-00001.parquet")
    parser.add_argument("--eval-samples", type=int, default=-1)
    parser.add_argument("--ratios", type=str, default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    parser.add_argument("--exp-name", type=str, default="qwen3-vl-4b-mmmu-finance")
    parser.add_argument("--method", type=str, default="prefixkv", choices=["prefixkv", "full"])
    parser.add_argument("--start-size", type=int, default=1)
    parser.add_argument("--recent-size", type=int, default=2047)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-image-size", type=int, default=768)
    parser.add_argument("--prompt-style", type=str, default="strict", choices=["strict", "fast"])
    parser.add_argument("--profile", action="store_true", default=False)
    parser.add_argument("--online-profile", action="store_true", default=False)
    parser.add_argument("--progress-every", type=int, default=1)
    parser.add_argument("--stage-every", type=int, default=1)
    parser.add_argument("--print-samples", action="store_true", default=True)
    parser.add_argument("--print-max-chars", type=int, default=4000)
    parser.add_argument("--local-files-only", action="store_true", default=True)
    parser.add_argument("--load-8bit", action="store_true")
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dump-topk", type=int, default=0, help="Per teacher token top-k to dump in details/log; 0 disables.")
    parser.add_argument("--generation-progress-every", type=int, default=0, help="Emit generation progress every N tokens; 0 disables.")
    parser.add_argument("--stop-on-answer-pattern", action="store_true", default=False, help="Stop generation early when answer marker appears.")
    parser.add_argument("--answer-pattern-check-every", type=int, default=64, help="Check answer marker every N generated tokens.")
    args = parser.parse_args()
    main(args)
