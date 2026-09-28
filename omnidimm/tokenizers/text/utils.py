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
from collections import defaultdict
from typing import Any

from tokenizers import Tokenizer


class FourMTextTokenizer:
    def __init__(self, text_tokenizer: Tokenizer, sentinel_to_id, sentinel_ids, pad_id, eos_id):
        self._original = text_tokenizer
        self.sentinel_to_id = sentinel_to_id
        self.sentinel_ids = sentinel_ids
        self.pad_id = pad_id
        self.eos_id = eos_id

    def __getattr__(self, name):
        try:
            return getattr(self._original, name)
        except AttributeError:
            return getattr(self, name)


def get_sentinel_to_id_mapping(tokenizer, match_str="[S_"):
    sentinel_tokens = {k: v for k, v in tokenizer.get_vocab().items() if k.startswith(match_str)}
    # Extract the sentinel token id, the id is of the form "[S_0]", "[S_1]", etc.
    sentinel_to_id = {
        int(k.split("_")[1][:-1]): v for k, v in sorted(sentinel_tokens.items(), key=lambda x: x[1])
    }
    return sentinel_to_id


def split_by_sentinel(seq_ids, sentinel_ids):
    splits = defaultdict(list)
    cur_sentinel = None
    for token in seq_ids:
        if token in sentinel_ids:
            cur_sentinel = token
        else:
            splits[cur_sentinel].append(token)

    return splits


def merge_span_masking(input_seq, decoder_seq, sentinel_ids):
    decoder_splits = split_by_sentinel(decoder_seq, sentinel_ids)
    out_seq = []
    for token in input_seq:
        if token in sentinel_ids:
            out_seq.extend(decoder_splits[token])
        else:
            out_seq.append(token)
    return out_seq


def init_4m_text_tokenizer(
    base_text_tokenizer: Tokenizer, num_sentinels, num_extra_tokens, num_extra_token_types, **kwargs
):
    text_tokenizer = base_text_tokenizer
    sentinel_to_id = get_sentinel_to_id_mapping(text_tokenizer)
    if sentinel_to_id:
        sentinel_to_id = sentinel_to_id
        sentinel_ids = set(sentinel_to_id.values())
        pad_id = text_tokenizer.token_to_id("[PAD]")
        eos_id = text_tokenizer.token_to_id("[EOS]")
    else:
        # Assume LlaMa tokenizer is used
        # Add sentinels to the tokenizer
        assert num_sentinels is not None, "Number of sentinels needs to be specified"
        text_tokenizer.add_special_tokens([f"[S_{sentinel}]" for sentinel in range(num_sentinels)])
        sentinel_to_id = get_sentinel_to_id_mapping(text_tokenizer)
        sentinel_ids = set(sentinel_to_id.values())

        # Add pad token if not already present
        if "[PAD]" not in text_tokenizer.get_vocab():
            # This is needed for LlaMa tokenizer
            # as it does not have a pad token by default
            text_tokenizer.add_special_tokens(["[PAD]"])
        pad_id = text_tokenizer.token_to_id("[PAD]")

        assert num_extra_tokens is not None and num_extra_token_types is not None
        # Add v0=0...255, v1=0...255, v2=0...255, and v3=0...255 tokens
        for i in range(num_extra_tokens):
            text_tokenizer.add_special_tokens([f"v{n}={i}" for n in range(num_extra_token_types)])

        # Use LlaMa EOS token
        eos_id = text_tokenizer.token_to_id("</s>")

    # Add the extras we care about as class instance variables instead
    fourm_text_tokenizer = FourMTextTokenizer(
        text_tokenizer=text_tokenizer,
        sentinel_to_id=sentinel_to_id,
        sentinel_ids=sentinel_ids,
        pad_id=pad_id,
        eos_id=eos_id,
    )

    return fourm_text_tokenizer
