import json
import os

import numpy as np
import torch


def slice2d(x, start, end):
    return x[:, :, start:end, ...]


def slice3d(x, start, end):
    return x[:, :, :, start:end, ...]


def slice1d(x, start, end):
    return x[:, start:end, ...]


DIM_TO_SLICE = {
    1: slice1d,
    2: slice2d,
    3: slice3d,
}


def obtain_cdf_num(score_sum, target_num, protect):
    all_sorted_scores = []
    for layer in range(len(score_sum)):
        score = score_sum[layer]
        sorted_score, _ = score.sort(descending=True)
        sorted_score = sorted_score / sorted_score.sum()
        sorted_score = sorted_score.cumsum(dim=0)
        all_sorted_scores.append(sorted_score)

    all_sorted_scores = torch.stack(all_sorted_scores)

    left = 0
    right = 1
    mid = 0
    while left < right:
        mid = (left + right) / 2.0
        index = torch.searchsorted(
            all_sorted_scores,
            torch.full((all_sorted_scores.size(0), 1), mid, device=all_sorted_scores.device),
            right=False,
        )
        count = all_sorted_scores.shape[-1] - (index.squeeze(-1) + 1)
        count = count - protect

        count[count < 0] = 0
        count = count.sum()
        if abs(count - target_num) < 5:
            break
        if count < target_num:
            right = mid
        else:
            left = mid

    index = torch.searchsorted(
        all_sorted_scores,
        torch.full((all_sorted_scores.size(0), 1), mid, device=all_sorted_scores.device),
        right=False,
    )
    count = all_sorted_scores.shape[-1] - (index.squeeze(-1) + 1)
    count = count - protect

    count[count < 0] = 0
    return count.cpu().numpy()


def normalize_model_name(model_name):
    return model_name.replace("/", "-").replace(" ", "-")


class PrefixKVQwen:
    def __init__(
        self,
        model_name=None,
        start_size=4,
        recent_size=512,
        k_seq_dim=2,
        v_seq_dim=2,
        ratio=0.0,
        distance=-25,
        layer_num=40,
        batch_size=1,
        profile=False,
        decode_compress=False,
    ):
        self.start_size = start_size
        self.recent_size = recent_size
        self.cache_size = start_size + recent_size
        self.k_seq_dim = k_seq_dim
        self.v_seq_dim = v_seq_dim
        self.k_slice = DIM_TO_SLICE[k_seq_dim]
        self.v_slice = DIM_TO_SLICE[v_seq_dim]

        self.batch_size = batch_size
        self.protect_size = 1
        self.distance = distance
        self.layer_num = layer_num

        self.selected_idxs = []
        self.ratio = ratio
        self.model_name = normalize_model_name(model_name or "qwen")
        self.profile = profile
        self.decode_compress = decode_compress
        self.enable_dynamic_cache = os.environ.get("PREFIXKV_ENABLE_DYNAMIC_CACHE", "1") == "1"
        self._warned_no_attn = False
        self._warned_no_compress = False

    def _to_legacy_cache(self, past_key_values):
        if past_key_values is None:
            return None, None
        if isinstance(past_key_values, (list, tuple)):
            return past_key_values, None
        if hasattr(past_key_values, "to_legacy_cache"):
            legacy = past_key_values.to_legacy_cache()
            return legacy, type(past_key_values)
        # transformers>=4.5x DynamicCache path (no to_legacy_cache API).
        if hasattr(past_key_values, "layers"):
            if not self.enable_dynamic_cache:
                return None, None
            try:
                legacy = [(layer.keys, layer.values) for layer in past_key_values.layers]
                return legacy, ("dynamic_layers", past_key_values)
            except Exception:
                return None, None
        return None, None

    def _from_legacy_cache(self, legacy_cache, cache_type):
        if cache_type is None:
            return legacy_cache
        if isinstance(cache_type, tuple) and len(cache_type) == 2 and cache_type[0] == "dynamic_layers":
            cache_obj = cache_type[1]
            for i, (k, v) in enumerate(legacy_cache):
                cache_obj.layers[i].keys = k
                cache_obj.layers[i].values = v
            return cache_obj
        if hasattr(cache_type, "from_legacy_cache"):
            return cache_type.from_legacy_cache(legacy_cache)
        return legacy_cache

    def _load_ratio_conf(self):
        conf_path = f"confs/prefixkv_{self.model_name}_{str(self.ratio)}.json"
        if os.path.exists(conf_path):
            with open(conf_path, "r", encoding="utf-8") as f:
                ratios = np.array(json.load(f))
            return ratios
        # Fallback: use a constant ratio for each layer.
        return np.full(self.layer_num, self.ratio, dtype=np.float32)

    def __call__(self, past_key_values, num_of_token=None, attentions=None):
        legacy_cache, cache_type = self._to_legacy_cache(past_key_values)
        if legacy_cache is None:
            if not self._warned_no_attn:
                if hasattr(past_key_values, "layers") and not self.enable_dynamic_cache:
                    print(
                        "[WARN] PrefixKV disabled: DynamicCache detected. "
                        "Set PREFIXKV_ENABLE_DYNAMIC_CACHE=1 to try experimental compression path.",
                        flush=True,
                    )
                else:
                    print(
                        f"[WARN] PrefixKV disabled: unsupported cache type {type(past_key_values)}",
                        flush=True,
                    )
                self._warned_no_attn = True
            return past_key_values

        if attentions is None:
            if not self._warned_no_attn:
                print(
                    f"[WARN] PrefixKV disabled: attentions is None (model={self.model_name}, ratio={self.ratio}).",
                    flush=True,
                )
                self._warned_no_attn = True
            return past_key_values

        attn_score = [attention.mean(dim=1) for attention in attentions]
        seq_lens = np.array([p[0].size(self.k_seq_dim) for p in legacy_cache])

        if attn_score[0].shape[-2] > 1:
            attn_score = torch.stack(attn_score).float()
            self.score_sum = attn_score.sum(dim=-2)
            has_prefill = True
        else:
            has_prefill = False

        if not has_prefill and not self.decode_compress:
            return past_key_values

        if has_prefill:
            assert np.all(seq_lens == num_of_token)
            assert np.all(seq_lens == seq_lens[0])

            if self.profile:
                target_num = seq_lens.sum() * self.ratio
                forget_nums = obtain_cdf_num(
                    self.score_sum[:, 0, : attn_score.shape[-1]],
                    target_num,
                    self.start_size + self.protect_size,
                )
                assert forget_nums.sum() >= 0
                if forget_nums.sum() != 0:
                    forget_nums = forget_nums * target_num / forget_nums.sum()
                else:
                    assert target_num == 0
                forget_nums = forget_nums.astype(np.int32)
                self.ratios = forget_nums / seq_lens
                os.makedirs("samples", exist_ok=True)
                with open(
                    f"samples/prefixkv_{self.model_name}_{str(self.ratio)}.jsonl",
                    "a",
                    encoding="utf-8",
                ) as f:
                    f.write(json.dumps([v / attn_score.shape[-1] for v in forget_nums.tolist()]) + "\n")
                    f.flush()
            else:
                self.ratios = self._load_ratio_conf()
                forget_nums = (self.ratios * seq_lens).round().astype(np.int32)
        else:
            forget_nums = (seq_lens - num_of_token * (1 - self.ratios)).astype(np.int32)
            forget_nums[forget_nums < 0] = 0

        if np.all(forget_nums <= 0):
            if has_prefill and not self._warned_no_compress:
                print(
                    f"[WARN] PrefixKV no-op: forget_nums all zero (model={self.model_name}, ratio={self.ratio}).",
                    flush=True,
                )
                self._warned_no_compress = True
            return past_key_values

        if has_prefill:
            # One-line visibility of effective compression budget per prefill call.
            print(
                f"[KV] ratio={self.ratio} prefill_forget_total={int(forget_nums.sum())} layers={len(forget_nums)}",
                flush=True,
            )

        if has_prefill:
            past_key_values_return = []
            self.selected_idxs = []

            for idx in range(min(self.layer_num, len(legacy_cache))):
                forget_num = forget_nums[idx]
                assert forget_num >= 0
                seq_len = seq_lens[idx]
                selected_idx = (
                    torch.argsort(self.score_sum[idx, :, self.start_size : (seq_len - self.protect_size)])[:, forget_num:]
                    + self.start_size
                )
                selected_idx = selected_idx.sort().values

                device = selected_idx.device
                pre = torch.arange(self.start_size, device=device).unsqueeze(0).expand(self.batch_size, -1)
                post = torch.tensor([seq_len - self.protect_size], device=device).unsqueeze(0).expand(self.batch_size, -1)
                selected_idx = torch.cat([pre, selected_idx, post], dim=-1)

                if self.distance > 0:
                    self.selected_idxs.append(self.distance)
                else:
                    self.selected_idxs.append(seq_len - forget_num + self.distance)
                    if self.selected_idxs[-1] < 1:
                        assert selected_idx.shape[-1] >= 3
                        self.selected_idxs[-1] = selected_idx.shape[-1] // 2

                k, v = legacy_cache[idx]
                selected_idx = selected_idx.to(k.device)

                k_select = k.gather(
                    dim=-2,
                    index=selected_idx.view(self.batch_size, 1, -1, 1).expand(-1, k.shape[1], -1, k.shape[-1]),
                )
                v_select = v.gather(
                    dim=-2,
                    index=selected_idx.view(self.batch_size, 1, -1, 1).expand(-1, v.shape[1], -1, v.shape[-1]),
                )
                past_key_values_return.append([k_select, v_select])

            return self._from_legacy_cache(past_key_values_return, cache_type)

        past_key_values_return = []
        for i, (k, v) in enumerate(legacy_cache):
            if forget_nums[i] == 0:
                past_key_values_return.append([k, v])
                continue
            seq_len = seq_lens[i]
            selected_idx = self.selected_idxs[i]
            past_key_values_return.append(
                [
                    torch.cat(
                        [
                            self.k_slice(k, 0, selected_idx),
                            self.k_slice(k, selected_idx + 1, seq_len),
                        ],
                        dim=self.k_seq_dim,
                    ),
                    torch.cat(
                        [
                            self.v_slice(v, 0, selected_idx),
                            self.v_slice(v, selected_idx + 1, seq_len),
                        ],
                        dim=self.v_seq_dim,
                    ),
                ]
            )
        return self._from_legacy_cache(past_key_values_return, cache_type)
