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
import datetime
import os
import sys
from typing import Union

import torch
import torch.distributed as dist
import torch.nn as nn
from loguru import logger
from omegaconf import DictConfig
from torch.nn.parallel import DistributedDataParallel as DDP


def pprint(*args, **kwargs):
    if is_main_process():
        print(*args, **kwargs)


def fsdp_dp_info(fsdp_module):
    pg = fsdp_module.process_group
    # HYBRID_SHARD can use a tuple: (shard_pg, replicate_pg)
    if isinstance(pg, tuple):
        shard_pg, replicate_pg = pg
        return {
            "data_parallel_world_size": dist.get_world_size(replicate_pg),
            "data_parallel_rank": dist.get_rank(replicate_pg),
            "shard_group_world_size": dist.get_world_size(shard_pg),
            "shard_group_rank": dist.get_rank(shard_pg),
        }
    else:
        return {
            "data_parallel_world_size": dist.get_world_size(pg),
            "data_parallel_rank": dist.get_rank(pg),
        }


def is_main_process():
    return get_rank() == 0


def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def safe_exit(exit_code=0):
    """Exit distributed code safely."""
    if dist.is_initialized():
        try:
            dist.barrier()  # optional: sync before exit
            dist.destroy_process_group()
        except Exception as e:
            print(f"Warning: error during destroy_process_group: {e}", flush=True)
    sys.exit(exit_code)


def barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def unwrap_model(model: Union[nn.Module, DDP]) -> nn.Module:
    """
    Unwraps the model from DistributedDataParallel if it is wrapped.
    """
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return model.module
    return model


def init_distributed_mode(cfg: DictConfig):
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        cfg.world_size = int(os.environ["WORLD_SIZE"])
        cfg.local_rank = int(os.environ["LOCAL_RANK"])
    else:
        logger.info("Not using distributed mode")
        return None

    torch.cuda.set_device(cfg.local_rank)
    if dist.is_available() and not dist.is_initialized():
        # Single-process generation / eval never issues NCCL collectives, yet the
        # eager `device_id=` NCCL connect below trips on environments whose system
        # NCCL build mismatches the bundled one ("CUDA driver version is
        # insufficient for CUDA runtime version") even when plain CUDA is healthy.
        # A CPU gloo group keeps is_initialized()/get_rank()/barrier() working for
        # world_size==1 without ever touching NCCL — single-GPU inference issues no
        # CUDA collectives, so nothing in this path needs the NCCL backend.
        if cfg.world_size == 1:
            logger.info(
                "Single process (world_size=1): initializing CPU gloo group, skipping NCCL"
            )
            dist.init_process_group(
                backend="gloo",
                init_method=cfg.url,
                world_size=1,
                rank=rank,
                timeout=datetime.timedelta(seconds=4800),
            )
            return torch.device("cuda", cfg.local_rank)
        logger.info(
            "| distributed init (rank {}): {}, gpu {}".format(rank, cfg.url, cfg.local_rank),
            flush=True,
        )
        # Set timeout to 1h20 in case some long download of dataset has to happen
        dist.init_process_group(
            backend=cfg.backend,
            init_method=cfg.url,
            world_size=cfg.world_size,
            rank=rank,
            device_id=torch.device("cuda", cfg.local_rank),
            timeout=datetime.timedelta(4800),
        )
        dist.barrier()

        return torch.device("cuda", cfg.local_rank)
    elif dist.is_initialized():
        return torch.device("cuda", cfg.local_rank)

    return None
