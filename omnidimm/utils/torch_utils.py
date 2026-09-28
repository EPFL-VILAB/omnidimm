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
import torch


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def sample_to_device(sample, device):
    for k, val in sample.items():
        if isinstance(val, torch.Tensor):
            sample[k] = val.to(device, non_blocking=True)
        elif isinstance(val, dict):
            sample[k] = sample_to_device(val, device)
    return sample


def dtype_from_str(dtype: str):
    if dtype in ["float16", "fp16"]:
        return torch.float16
    elif dtype in ["bfloat16", "bf16"]:
        return torch.bfloat16
    elif dtype in ["float32", "fp32"]:
        return torch.float32
    else:
        raise ValueError(f"Invalid dtype: {dtype}")


def tensor_stats(tensor: torch.Tensor) -> str:
    return (
        f"{tensor.shape} {tensor.dtype} ∈ [{tensor.min():.2f}, {tensor.max():.2f}]"
        f" {tensor.mean():.2f}±{tensor.std():.4f}"
    )
