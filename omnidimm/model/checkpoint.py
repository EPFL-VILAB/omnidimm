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
import ast
import json

from loguru import logger
from safetensors.torch import load as load_st


def parse_metadata(metadata_str):
    metadata = {}
    for k, v in metadata_str.items():
        try:
            v_parsed = ast.literal_eval(v)
        except:
            v_parsed = v
        metadata[k] = v_parsed
    return metadata


def load_safetensors(safetensors_path, return_metadata=True):
    with open(safetensors_path, "rb") as f:
        data = f.read()

    tensors = load_st(data)

    if not return_metadata:
        return tensors

    n_header = data[:8]
    n = int.from_bytes(n_header, "little")
    metadata_bytes = data[8 : 8 + n]
    header = json.loads(metadata_bytes)
    metadata = header.get("__metadata__", {})
    metadata = parse_metadata(metadata)

    return tensors, metadata


def pad_state_dict_to_live_shapes(model, ckpt_state_dict):
    """Pad checkpoint tensors smaller than the live model's parameters.

    For each key whose checkpoint shape is dim-wise <= the live shape (e.g. a
    text embedding/projection that grew when extra vocab tokens were added),
    copy the old weights into the leading slice of a tensor cloned from the
    live model so the appended positions retain their fresh initialization.
    Keys whose shapes are otherwise incompatible are dropped so that a
    subsequent `load_state_dict(..., strict=False)` does not raise.

    Emits a WARNING whenever any key is padded so callers know the checkpoint
    and model didn't match exactly.
    """
    live_state_dict = model.state_dict()
    resized = []
    skipped = []
    for k in list(ckpt_state_dict.keys()):
        if k not in live_state_dict:
            continue
        old = ckpt_state_dict[k]
        new = live_state_dict[k]
        if old.shape == new.shape:
            continue
        if old.ndim != new.ndim or any(o > n for o, n in zip(old.shape, new.shape)):
            skipped.append((k, tuple(old.shape), tuple(new.shape)))
            del ckpt_state_dict[k]
            continue
        padded = new.clone()
        slices = tuple(slice(0, s) for s in old.shape)
        padded[slices] = old.to(dtype=padded.dtype, device=padded.device)
        ckpt_state_dict[k] = padded
        resized.append((k, tuple(old.shape), tuple(new.shape)))

    if resized:
        logger.warning(
            f"Embedding merge fix applied: padded {len(resized)} parameter(s) from "
            "checkpoint to match live model (old weights kept in the leading slice, "
            "new positions left at fresh init)."
        )
        for k, os_, ns in resized:
            logger.info(f"  resized: {k} {os_} -> {ns}")
    for k, os_, ns in skipped:
        logger.warning(
            f"Skipping incompatible key {k}: checkpoint shape {os_} "
            f"cannot fit into live shape {ns}"
        )
    return ckpt_state_dict


def load_fm_checkpoint(model, checkpoint):
    """Load a 3D-4M `.pth` / `.pt` checkpoint into ``model`` with ``strict=False``,
    auto-padding any embedding parameters whose vocab grew since the checkpoint
    was saved (see :func:`pad_state_dict_to_live_shapes`).

    Accepts either a raw state-dict or the surrounding dict that wraps it under
    a ``"model"`` key (the format produced by the FM trainers).
    """
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint
    state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
    state_dict = pad_state_dict_to_live_shapes(model, state_dict)
    return model.load_state_dict(state_dict, strict=False)
