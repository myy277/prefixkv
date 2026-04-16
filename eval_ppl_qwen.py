import argparse
import datetime
import json
import os
import random
from io import BytesIO

import requests
import torch
from accelerate import Accelerator
from accelerate.utils import gather_object
from PIL import Image
from torch.nn import CrossEntropyLoss
from tqdm import tqdm
from transformers import set_seed

from builder_qwen import load_pretrained_qwen
from patch_attention_forward_qwen import patch_qwen_attention_forward
from prefixkv_qwen import PrefixKVQwen


def load_image(image_file, max_image_size=1024):
    if image_file.startswith("http://") or image_file.startswith("https://"):
        response = requests.get(image_file, timeout=30)
        image = Image.open(BytesIO(response.content)).convert("RGB")
    else:
        image = Image.open(image_file).convert("RGB")
    if max_image_size and max(image.size) > max_image_size:
        w, h = image.size
        scale = float(max_image_size) / float(max(w, h))
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        image = image.resize(new_size)
    return image


def build_qa_item(item, data_path):
    if "mm-vet" in data_path:
        return item["question"], item["answer"], item.get("image", None)

    question = item["conversations"][0]["value"]
    answer = item["conversations"][1]["value"]
    image_name = item.get("image", None)
    return question, answer, image_name


def build_initial_inputs(question, image_path, is_vl, tokenizer, processor, device, max_image_size=1024):
    if is_vl:
        image = load_image(image_path, max_image_size=max_image_size)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question},
                ],
            }
        ]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = processor(text=[prompt], images=[image], return_tensors="pt")
        model_inputs = {k: v.to(device) for k, v in model_inputs.items()}
        return model_inputs

    prompt = f"Question: {question}\nAnswer:"
    tokenized = tokenizer(prompt, return_tensors="pt")
    return {
        "input_ids": tokenized.input_ids.to(device),
        "attention_mask": tokenized.attention_mask.to(device),
    }


def main(args):
    set_seed(0)
    accelerator = Accelerator()

    if args.method == "prefixkv":
        patch_qwen_attention_forward()

    with open(args.data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if args.eval_samples > 0:
        data = data[: args.eval_samples]
    random.shuffle(data)

    tokenizer, processor, model, is_vl, _ = load_pretrained_qwen(
        model_path=args.model_path,
        load_8bit=args.load_8bit,
        load_4bit=args.load_4bit,
        device=accelerator.device,
        device_map=accelerator.device if accelerator.num_processes > 1 else "auto",
        local_files_only=args.local_files_only,
    )
    model.eval()

    loss_fn = CrossEntropyLoss(reduction="none")
    nlls = []
    sample_details = []
    os.makedirs(f"logs/{args.exp_name}", exist_ok=True)

    text_layer_num = getattr(model.config, "num_hidden_layers", None)
    if text_layer_num is None and hasattr(model.config, "text_config"):
        text_layer_num = getattr(model.config.text_config, "num_hidden_layers", 32)
    if text_layer_num is None:
        text_layer_num = 32

    with accelerator.split_between_processes(data, apply_padding=True) as batched_data:
        for item in tqdm(batched_data):
            current_nll = []
            question, answer, image_name = build_qa_item(item, args.data_path)
            image_path = os.path.join(args.image_path, image_name) if image_name else None

            if not isinstance(answer, str):
                continue

            if args.method == "prefixkv":
                kv_cache = PrefixKVQwen(
                    model_name=os.path.basename(args.model_path.rstrip("/")),
                    start_size=args.start_size,
                    recent_size=args.recent_size,
                    k_seq_dim=2,
                    v_seq_dim=2,
                    ratio=args.ratio,
                    layer_num=text_layer_num,
                    profile=args.profile,
                )
            else:
                kv_cache = None

            model_inputs = build_initial_inputs(
                question=question,
                image_path=image_path,
                is_vl=is_vl,
                tokenizer=tokenizer,
                processor=processor,
                device=model.device,
                max_image_size=args.max_image_size,
            )

            answer_ids = tokenizer.encode(
                answer,
                add_special_tokens=False,
                return_tensors="pt",
            ).to(model.device)

            if answer_ids.shape[-1] == 0:
                continue

            past_key_values = None
            num_of_token = 0

            for idx in range(answer_ids.shape[-1]):
                with torch.no_grad():
                    if past_key_values is None:
                        outputs = model(
                            **model_inputs,
                            past_key_values=past_key_values,
                            use_cache=True,
                            output_attentions=(args.method == "prefixkv"),
                        )
                        logits = outputs.logits
                        num_of_token += logits.shape[1]
                        past_key_values = outputs.past_key_values
                        attentions = outputs.attentions if args.method == "prefixkv" else None

                        next_logits = logits[:, -1, :]
                        label = answer_ids[:, idx].to(next_logits.device)
                        neg_log_likelihood = loss_fn(next_logits, label)

                        if kv_cache is not None:
                            past_key_values = kv_cache(past_key_values, num_of_token, attentions)
                    else:
                        cur_input_ids = answer_ids[:, idx - 1 : idx]
                        outputs = model(
                            input_ids=cur_input_ids,
                            past_key_values=past_key_values,
                            use_cache=True,
                            output_attentions=(args.method == "prefixkv"),
                        )
                        logits = outputs.logits
                        num_of_token += logits.shape[1]
                        past_key_values = outputs.past_key_values
                        attentions = outputs.attentions if args.method == "prefixkv" else None

                        next_logits = logits[:, -1, :]
                        label = answer_ids[:, idx].to(next_logits.device)
                        neg_log_likelihood = loss_fn(next_logits, label)

                        if kv_cache is not None:
                            past_key_values = kv_cache(past_key_values, num_of_token, attentions)

                    current_nll.append(neg_log_likelihood.cpu())

            nlls.append(current_nll)

            if len(current_nll) > 0:
                nll_tensor = torch.stack(current_nll).float().squeeze(-1)
                sample_ppl = torch.exp(nll_tensor.mean()).item()
                sample_details.append(
                    {
                        "question": question,
                        "answer": answer,
                        "image": image_name,
                        "token_len": int(answer_ids.shape[-1]),
                        "sample_ppl": sample_ppl,
                    }
                )

    nlls = gather_object(nlls)[: len(data)]
    sample_details = gather_object(sample_details)
    nlls = [n for nl in nlls for n in nl]
    if len(nlls) == 0:
        raise RuntimeError("No valid samples produced NLL values. Please check data format.")

    ppl = torch.exp(torch.stack(nlls).mean())
    if accelerator.is_main_process:
        time = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        log_path = f"logs/{args.exp_name}/{time}.txt"
        with open(log_path, "a", encoding="utf-8") as f:
            f.write("Args:\n")
            f.write(json.dumps(vars(args), indent=2))
            f.write("\n")
            f.write(f"{ppl.item()}\n")

        detail_path = f"logs/{args.exp_name}/{time}_details.jsonl"
        with open(detail_path, "w", encoding="utf-8") as f:
            for row in sample_details:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        preview_path = f"logs/{args.exp_name}/{time}_preview.json"
        with open(preview_path, "w", encoding="utf-8") as f:
            json.dump(sample_details[: args.preview_samples], f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="./models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--data-path", type=str, default="./data/mm-vet/mm-vet.json")
    parser.add_argument("--image-path", type=str, default="./data/mm-vet/images")
    parser.add_argument("--load-8bit", action="store_true")
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--start-size", type=int, default=1)
    parser.add_argument("--recent-size", type=int, default=2047)
    parser.add_argument("--eval-samples", type=int, default=100)
    parser.add_argument("--exp-name", type=str, default="qwen-7b")
    parser.add_argument("--method", type=str, default="prefixkv")
    parser.add_argument("--ratio", type=float, default=0.2)
    parser.add_argument("--profile", action="store_true", default=False)
    parser.add_argument("--local-files-only", action="store_true", default=False)
    parser.add_argument("--preview-samples", type=int, default=3)
    parser.add_argument("--max-image-size", type=int, default=1024)
    args = parser.parse_args()

    args.exp_name = args.exp_name + "/" + args.method + "/" + str(args.ratio)
    main(args)
