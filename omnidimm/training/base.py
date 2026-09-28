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
import os
import random
import sys
from abc import ABC
from typing import Optional

import numpy as np
import safetensors.torch as st
import torch
import torch.backends.cudnn as cudnn
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from omnidimm.utils.distributed import (
    get_rank,
    init_distributed_mode,
    is_dist_avail_and_initialized,
    is_main_process,
)
from omnidimm.utils.torch_utils import sample_to_device


class BaseTrainer(ABC):
    def __init__(self, cfg: DictConfig, save_config=True):
        # Writes distributed configuration in cfg.distributed including world size and local rank
        device = init_distributed_mode(cfg.distributed)

        # Define model in self.model
        self.cfg = cfg
        self._device = torch.device(self.cfg.device) if device is None else device
        logger.info(f"Using device: {self._device}")

        if not self.cfg.debug:
            # Reduce logging level to INFO, so that DEBUG and TRACE are not shown
            logger.remove()
            logger.add(sys.stderr, level="INFO")

        if is_main_process():
            logger.info(f"Current directory: {os.getcwd()}")
            if save_config:
                with open("config.yaml", "w") as f:
                    OmegaConf.save(cfg, f)
        else:
            logger.remove()
            logger.add(sys.stderr, level="WARNING")

        self.seed_randomness()

        # To be defined in the child class
        self.optimizer: torch.optim.Optimizer | None = None
        self.model_ema = None
        self.scheduler = None
        self.scaler = None

    def prepare_train(self):
        pass

    def train(self):
        raise NotImplementedError()

    def test(self):
        raise NotImplementedError()

    @property
    def device(self):
        return getattr(self, "_device", torch.device(self.cfg.device))

    def move_sample_to_device(self, sample):
        return sample_to_device(sample, self.device)

    @staticmethod
    def unwrap_model(model) -> torch.nn.Module:
        """Retrieves a model from a DDP wrapper, if necessary."""
        return model.module if hasattr(model, "module") else model

    def save_model(self, epoch: Optional[int] = None, step: Optional[int] = None, is_best=False):
        assert (
            epoch is not None or step is not None
        ), "Either epoch or step must be provided for saving the model."
        os.makedirs("checkpoints", exist_ok=True)
        if is_best:
            model_path = os.path.join("checkpoints", "best.pth")
        else:
            model_path = os.path.join("checkpoints", "last.pth")
        if is_main_process():
            state_dict = {
                "epoch": epoch + 1 if epoch is not None else -1,
                "step": step + 1 if step is not None else -1,
                "random_states": (
                    random.getstate(),
                    np.random.get_state(),
                    torch.get_rng_state(),
                    (torch.cuda.get_rng_state() if torch.cuda.is_available() else None),
                ),
                "model": self.unwrap_model(self.model).state_dict(),
            }
            if self.optimizer is not None:
                state_dict["optimizer"] = self.optimizer.state_dict()
            if self.model_ema is not None:
                state_dict["model_ema"] = self.unwrap_model(self.model_ema).state_dict()
            if self.scheduler is not None:
                state_dict["scheduler"] = self.scheduler.state_dict()
            if self.scaler is not None:
                state_dict["scaler"] = self.scaler.state_dict()
            torch.save(state_dict, model_path)

    def load_model(self):
        """Load checkpoint to self.model"""
        if os.path.isfile(self.cfg.pretrained_model_path) and self.cfg.load_pretrained:
            checkpoint_file = self.cfg.pretrained_model_path

            if self.cfg.pretrained_model_path.endswith(".safetensors"):
                checkpoint = st.load_file(checkpoint_file)
                self.model.load_state_dict(checkpoint)
                device = torch.device(f"cuda:{self.cfg.distributed.local_rank}")
                self.model.to(device)
            else:
                checkpoint = torch.load(
                    checkpoint_file, map_location=self.device, weights_only=False
                )
                self.model.load_state_dict(checkpoint["model"])

            if not self.cfg.eval_only:
                self.start_epoch = int(checkpoint["epoch"])
                self.start_step = checkpoint["step"] if "step" in checkpoint else None
                random.setstate(checkpoint["random_states"][0])
                np.random.set_state(checkpoint["random_states"][1])
                torch.set_rng_state(checkpoint["random_states"][2].cpu())
                if torch.cuda.is_available():
                    torch.cuda.set_rng_state(checkpoint["random_states"][3].cpu())

                if self.model_ema is not None:
                    self.model_ema.module.load_state_dict(checkpoint["model_ema"])

                assert self.optimizer is not None, "Undefined optimizer"
                self.optimizer.load_state_dict(checkpoint["optimizer"])

                if self.scheduler is not None and "scheduler" in checkpoint:
                    self.scheduler.load_state_dict(checkpoint["scheduler"])

            logger.success(f"Loaded model from checkpoint {checkpoint_file}")
        else:
            if self.cfg.load_pretrained:
                logger.warning(f"Could not find checkpoint in {self.cfg.pretrained_model_path}")
            if self.cfg.eval_only:
                if self.model.is_loaded:
                    logger.warning("Not loading custom checkpoint but using pretrained model")
                else:
                    raise FileNotFoundError("Cannot evaluate with untrained model")
            self.start_epoch = 0
            self.start_step = None

        if is_dist_avail_and_initialized():
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[self.cfg.distributed.local_rank],
                find_unused_parameters=self.cfg.distributed.find_unused_parameters,
            )

    def prepare_data_loader(self, data_loader):
        return data_loader

    def seed_randomness(self):
        seed = self.cfg.seed + get_rank()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self._device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            cudnn.benchmark = True
