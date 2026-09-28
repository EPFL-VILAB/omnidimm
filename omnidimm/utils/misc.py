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
import collections.abc
import functools
import hashlib
import inspect
import signal
from collections import OrderedDict
from itertools import repeat
from typing import Tuple

import numpy as np
import torch

MAX_UINT8 = np.iinfo(np.uint8).max  # 255

GPU_FLOPS = {
    "NVIDIA GH200 120GB": {  # https://resources.nvidia.com/en-us-grace-cpu/grace-hopper-superchip?ncid=no-ncid
        torch.float32: 494e12 if torch.backends.cudnn.allow_tf32 else 67e12,
        torch.bfloat16: 990e12,
        torch.float16: 990e12,
    },
    "NVIDIA H100 80GB HBM3": {  # https://www.nvidia.com/en-us/data-center/h100/
        torch.float32: 494e12 if torch.backends.cudnn.allow_tf32 else 67e12,
        torch.bfloat16: 990e12,
        torch.float16: 990e12,
    },
    "NVIDIA H200": {  # https://resources.nvidia.com/en-us-grace-cpu/grace-hopper-superchip?ncid=no-ncid
        torch.float32: 494e12 if torch.backends.cudnn.allow_tf32 else 67e12,
        torch.bfloat16: 990e12,
        torch.float16: 990e12,
    },
    "NVIDIA B200": {  # https://www.spheron.network/blog/nvidia-b200-complete-guide/
        torch.float32: 1100e12 if torch.backends.cudnn.allow_tf32 else 75e12,
        torch.bfloat16: 2250e12,
        torch.float16: 2250e12,
    },
    "NVIDIA A100-SXM4-80GB": {  # https://www.nvidia.com/en-us/data-center/h100/
        torch.float32: 156e12 if torch.backends.cudnn.allow_tf32 else 20e12,
        torch.bfloat16: 312e12,
        torch.float16: 312e12,
    },
}


class LRUCacheDict(OrderedDict):
    def __init__(self, max_size: int):
        super().__init__()
        self.max_size = max_size

    def __setitem__(self, key, value):
        if key in self:
            self.move_to_end(key)
        elif len(self) >= self.max_size:
            self.popitem(last=False)  # Remove the oldest item
        super().__setitem__(key, value)


def get_filtered_kwargs(obj, kwargs):
    sig = inspect.signature(obj)
    supports_kwargs = any(param.kind == param.VAR_KEYWORD for param in sig.parameters.values())

    if supports_kwargs:
        # If **kwargs are supported, pass all arguments
        return kwargs
    else:
        # Otherwise, filter out the unsupported arguments
        return {k: v for k, v in kwargs.items() if k in sig.parameters}


def generate_uint15_hash(seed_str):
    """Generates a hash of the seed string as an unsigned int15 integer"""
    return int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest(), 16) % (2**15)


# From PyTorch internals
def _ntuple(n):
    def parse(x) -> Tuple:
        if isinstance(x, collections.abc.Iterable):
            return tuple(x)
        return tuple(repeat(x, n))

    return parse


def timeout(seconds=30 * 60):

    def decorator(func):

        @functools.wraps(func)
        def wrapper(*args, **kwargs):

            def handle_timeout(signum, frame):
                raise TimeoutError(f"Timed out after {seconds} seconds")

            signal.signal(signal.SIGALRM, handle_timeout)
            signal.alarm(seconds)

            result = func(*args, **kwargs)

            signal.alarm(0)

            return result

        return wrapper

    return decorator


to_1tuple = _ntuple(1)
to_2tuple = _ntuple(2)
to_3tuple = _ntuple(3)
to_4tuple = _ntuple(4)
to_ntuple = _ntuple
