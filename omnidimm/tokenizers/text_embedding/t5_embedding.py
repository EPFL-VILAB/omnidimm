# Copyright 2026 EPFL VILAB
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# T5 code from 4m-dev: 4m-dev/utils/t5/t5_embedder.py

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, T5EncoderModel

DEFAULT_T5_MODEL = "google/t5-v1_1-xxl"


def resolve_torch_dtype(value: Any, default: torch.dtype = torch.bfloat16) -> torch.dtype:
    """Resolve a config/env dtype value without passing a string to Transformers."""
    if value is None:
        return default
    if isinstance(value, torch.dtype):
        return value
    if isinstance(value, str):
        name = value.removeprefix("torch.").lower()
        candidates = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
            "float64": torch.float64,
            "fp64": torch.float64,
        }
        if name in candidates:
            return candidates[name]
    raise ValueError(f"unsupported T5 dtype {value!r}")


class T5Embedder:

    def __init__(
        self,
        device,
        model_name=DEFAULT_T5_MODEL,
        *,
        model_kwargs=None,
        torch_dtype=None,
        sequence_max_length=None,
        cache_dir: str | os.PathLike[str] | None = None,
        token: str | None = None,
        **kwargs,
    ):
        self.device = torch.device(device)
        self.torch_dtype = resolve_torch_dtype(torch_dtype)
        self.max_length = sequence_max_length
        self.model_name = model_name
        if model_kwargs is None:
            model_kwargs = {
                "low_cpu_mem_usage": True,
                "torch_dtype": self.torch_dtype,
                "use_safetensors": True,
            }
            model_kwargs["device_map"] = {"shared": self.device, "encoder": self.device}
        else:
            model_kwargs = dict(model_kwargs)

        token = token or os.environ.get("OMNIDIMM_HF_TOKEN") or os.environ.get("HF_TOKEN")
        load_kwargs = {}
        if cache_dir is not None:
            load_kwargs["cache_dir"] = str(Path(cache_dir))
            model_kwargs.setdefault("cache_dir", str(Path(cache_dir)))
        if token:
            load_kwargs["token"] = token
            model_kwargs.setdefault("token", token)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **load_kwargs)
        self.model = T5EncoderModel.from_pretrained(model_name, **model_kwargs).eval()

    def get_text_embeddings(self, texts):

        if isinstance(texts, str):
            texts = [texts]

        if self.max_length:
            text_tokens_and_mask = self.tokenizer(
                texts,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_attention_mask=True,
                add_special_tokens=True,
                return_tensors="pt",
            )
        else:
            text_tokens_and_mask = self.tokenizer(
                texts, return_attention_mask=True, add_special_tokens=True, return_tensors="pt"
            )
        text_tokens_and_mask["input_ids"] = text_tokens_and_mask["input_ids"]
        text_tokens_and_mask["attention_mask"] = text_tokens_and_mask["attention_mask"]

        with torch.no_grad():
            text_encoder_embs = self.model(
                input_ids=text_tokens_and_mask["input_ids"].to(self.device),
                attention_mask=text_tokens_and_mask["attention_mask"].to(self.device),
            )["last_hidden_state"].detach()

        return (
            text_encoder_embs,
            text_tokens_and_mask["input_ids"],
            text_tokens_and_mask["attention_mask"],
        )
