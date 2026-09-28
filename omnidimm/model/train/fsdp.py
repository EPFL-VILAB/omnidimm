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
import json
import math
import os
import random
import shutil
import sys
import time as timepkg
from contextlib import nullcontext
from functools import partial
from time import time
from typing import Optional, Sized

import numpy as np
import optuna
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)
from tqdm import tqdm

try:
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
except ImportError:
    DefaultLoadPlanner = None  # type: ignore[assignment]

try:
    # Newer/stable FSDP2 import path (e.g. torch>=2.7).
    import torch.distributed.fsdp as _fsdp_mod

    fully_shard = getattr(_fsdp_mod, "fully_shard")
    MixedPrecisionPolicy = getattr(_fsdp_mod, "MixedPrecisionPolicy")
except (ImportError, AttributeError):
    # torch==2.4 composable FSDP2 path.
    from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard

try:
    from torch.distributed.device_mesh import init_device_mesh
except ImportError:
    init_device_mesh = None  # type: ignore[assignment]

try:
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        apply_activation_checkpointing,
        checkpoint_wrapper,
    )
except ImportError:
    checkpoint_wrapper = None
    apply_activation_checkpointing = None
    logger.warning("Activation checkpointing not available in this PyTorch version")

from omnidimm.data.shards import build_mixture_dataloader  # noqa: F401  re-exported for legacy callers
from omnidimm.model.checkpoint import load_safetensors
from omnidimm.model.blocks import Block, CrossAttentionBlock, DecoderBlock
from omnidimm.utils.distributed import (
    barrier,
    get_world_size,
    is_dist_avail_and_initialized,
    is_main_process,
    safe_exit,
)
from omnidimm.utils.logger import MetricLogger, SmoothedValue, WandbLogger
from omnidimm.utils.misc import GPU_FLOPS
from omnidimm.utils.runtime_diagnostics import record_iter
from omnidimm.utils.torch_utils import count_parameters, dtype_from_str

from omnidimm.training.base import BaseTrainer


class Trainer(BaseTrainer):
    def __init__(self, cfg: DictConfig, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)

        # Set datatype
        self.dtype = dtype_from_str(self.cfg.dtype)

        # Distributed training variables
        self.num_tasks = get_world_size()

        self.model: torch.nn.Module = instantiate(self.cfg.model)

        # Compute FSDP2 settings up-front so they can be reused when
        # converting an existing FSDP2 DCP checkpoint via start_from_existing
        # (mirrors slmm.modelling.scripts.clean_fsdp2_ckpt).
        if self.dtype == torch.bfloat16:
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
            )
        elif self.dtype == torch.float16:
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.float16,
                reduce_dtype=torch.float16,
            )
        else:
            mp_policy = MixedPrecisionPolicy()

        # ------------------------------------------------------------------
        # Hybrid Sharding (HSDP): shard within-node over NVLink, replicate
        # across nodes over the slower inter-node interconnect.
        # Set cfg.hsdp_gpus_per_node (e.g. 8 for H100 nodes) to enable.
        # When disabled, falls back to flat all-device FSDP2.
        # ------------------------------------------------------------------
        hsdp_gpus_per_node: int | None = self.cfg.get("hsdp_gpus_per_node", None)
        fsdp_mesh = None
        hsdp_enabled = False
        if hsdp_gpus_per_node is not None and init_device_mesh is not None:
            world_size = get_world_size()
            if world_size > hsdp_gpus_per_node and world_size % hsdp_gpus_per_node == 0:
                num_replicas = world_size // hsdp_gpus_per_node
                fsdp_mesh = init_device_mesh(
                    "cuda",
                    (num_replicas, hsdp_gpus_per_node),
                    mesh_dim_names=("replicate", "shard"),
                )
                hsdp_enabled = True
                logger.info(
                    f"HSDP enabled: {num_replicas} replica groups × "
                    f"{hsdp_gpus_per_node} GPUs/node (shard dim=NVLink, "
                    f"replicate dim=inter-node)"
                )
            else:
                logger.warning(
                    f"hsdp_gpus_per_node={hsdp_gpus_per_node} is incompatible with "
                    f"world_size={get_world_size()}, falling back to flat FSDP2"
                )

        # reshard_after_forward=False keeps parameters gathered in memory after
        # the forward pass so the backward all-gather is skipped, saving one
        # round of inter-node communication per transformer block at the cost of
        # ~2x peak memory per layer.  Set cfg.reshard_after_forward=false to enable.
        reshard_after_forward: bool = self.cfg.get("reshard_after_forward", True)

        self._mp_policy = mp_policy
        self._fsdp_mesh = fsdp_mesh
        self._reshard_after_forward = reshard_after_forward

        if self.cfg.start_from_existing:
            self.load_nonfsdp_model()

        if torch.cuda.is_available():
            self.model = self.model.to(torch.cuda.current_device())

        # BaseTrainer seeds with cfg.seed + rank, so freshly-initialized
        # parameters differ across ranks. After a partial-key load (a missing
        # key in load_state_dict, or a checkpoint that doesn't cover a newly
        # added modality) those keys retain their per-rank random init —
        # which would shard inconsistently under FSDP2. Broadcasting from
        # rank 0 forces all ranks to agree before sharding.
        if self.cfg.start_from_existing:
            self._broadcast_model_from_rank0()

        # Apply activation checkpointing before FSDP wrapping
        if (
            self.cfg.model.get("use_act_checkpoint", False)
            and apply_activation_checkpointing is not None
        ):

            def check_fn(submodule):
                """Determine which modules to checkpoint"""
                return isinstance(submodule, (Block, DecoderBlock, CrossAttentionBlock))

            apply_activation_checkpointing(
                self.model,
                checkpoint_wrapper_fn=checkpoint_wrapper,
                check_fn=check_fn,
            )
            logger.success("Applied activation checkpointing to transformer blocks")
        elif self.cfg.model.get("use_act_checkpoint", False):
            logger.warning(
                "Activation checkpointing requested but not available in this PyTorch version"
            )

        # torch.compile BEFORE fully_shard so the compiler sees the raw
        # computation graph and FSDP2 hooks stay outside the compiled region.
        if (
            self.cfg.get("torch_compile", True)
            and not self.cfg.debug
            and not (
                self.cfg.model.mup_settings is not None
                and self.cfg.model.mup_settings.get("use_mup", False)
                and self.cfg.model.mup_settings.get("do_coord_check", False)
            )
        ):
            # Use memory-efficient compilation settings
            compile_kwargs = {
                # "mode": "default",
                # "dynamic": True,
                # "fullgraph": False,
            }
            self.model.compile(**compile_kwargs)
            logger.success("Model compiled with torch.compile() using memory-efficient settings")

        fsdp_transformer_blocks = (Block, DecoderBlock, CrossAttentionBlock)
        for submodule in self.model.modules():
            if isinstance(submodule, fsdp_transformer_blocks):
                fully_shard(
                    submodule,
                    mesh=fsdp_mesh,
                    mp_policy=mp_policy,
                    reshard_after_forward=reshard_after_forward,
                )
        fully_shard(
            self.model,
            mesh=fsdp_mesh,
            mp_policy=mp_policy,
            reshard_after_forward=reshard_after_forward,
        )

        logger.info(
            f"FSDP2 enabled (world_size={get_world_size()}, dtype={self.dtype}, "
            f"mixed_precision={self.dtype != torch.float32}, "
            f"hsdp={hsdp_enabled}, reshard_after_forward={reshard_after_forward})"
        )

        # Verify activation checkpointing and log initial memory usage
        if self.cfg.model.get("use_act_checkpoint", False):
            self.verify_checkpointing()
        self.log_memory_usage(step=0, prefix="[Init] ")

        self.best_loss = float("inf")
        self.optuna_callback = None

        if cfg.use_wandb and is_main_process():
            self.writer = WandbLogger(cfg)
        else:
            self.writer = None

        if self.cfg.debug:
            torch.autograd.anomaly_mode.set_detect_anomaly(True)

    def prepare_train(self):
        if not self.cfg.epochs:
            if not self.cfg.total_tokens:
                logger.critical(
                    "Epochs and total tokens are both set to negative values, stopping training."
                )
                exit(1)
            else:
                train_dataset_size = self.cfg.epoch_size  # or len(dataset_train)
                self.cfg.epochs = math.ceil(
                    self.cfg.total_tokens
                    * 1e9
                    / (
                        (self.cfg.num_input_tokens + self.cfg.num_target_tokens)
                        * train_dataset_size
                    )
                )
                logger.info(f"Total tokens: {self.cfg.total_tokens}B")
                logger.info(f"Setting the number of epochs accordingly to {self.cfg.epochs}")
        elif self.cfg.total_tokens:
            logger.critical(
                f"Epochs {self.cfg.epochs} and total tokens {self.cfg.total_tokens} "
                "are both set and non-zero, stopping training."
            )
            exit(1)

        self.best_loss = float("inf")

        self.n_parameters = count_parameters(self.model)
        logger.debug(f"Model = {self.model}")
        logger.info(f"Number of params: {self.n_parameters / 1e6:_} M")

        # Training-only state — skip the train_dataloader build (and the
        # optimizer/scheduler/scaler that depend on it) under
        # `eval_only=true`. Mirrors fm_trainer.
        if not self.cfg.eval_only:
            self.train_dataloader = instantiate(self.cfg.train_dataloader, partition="train")

            self.num_training_steps_per_epoch = self.cfg.epoch_size // (
                self.cfg.batch_size * self.num_tasks
            )
            self.total_batch_size = self.cfg.batch_size * self.cfg.accum_iter * self.num_tasks

            batch_size_no_accum = self.cfg.batch_size * self.num_tasks
            logger.info(f"Number of training steps = {self.num_training_steps_per_epoch}")
            logger.info(
                "Number of training examples per epoch = "
                f"{batch_size_no_accum * self.num_training_steps_per_epoch}"
            )

            self.total_tokens = (
                self.cfg.epochs
                * batch_size_no_accum
                * self.num_training_steps_per_epoch
                * (self.cfg.num_input_tokens + self.cfg.num_target_tokens)
            )
            logger.info(f"Total tokens to be trained on = {self.total_tokens / 1e6:_.1f} M")

            self.optimizer = instantiate(
                self.cfg.optimizer, model=self.model, total_batch_size=self.total_batch_size
            )
            self.scaler = instantiate(self.cfg.scaler)

            self.lr_schedule_values, self.wd_schedule_values = instantiate(
                self.cfg.scheduler,
                epochs=self.cfg.epochs,
                total_batch_size=self.total_batch_size,
                num_training_steps_per_epoch=self.num_training_steps_per_epoch,
                optimizer=self.optimizer,
                num_tokens=self.total_tokens,
                model_size=self.unwrap_model(self.model).n_params_no_embedding,  # type: ignore
            )

        if not self.cfg.start_from_existing:
            self.load_model()

        logger.trace(OmegaConf.to_yaml(self.cfg))

    def train(self):
        if self.start_epoch < self.cfg.epochs:
            logger.info(
                f"Start training for {self.cfg.epochs} epochs from {self.start_epoch} epoch"
            )
            start_time = time()

            # Warm up torch.compile by running a dummy forward+backward pass.
            # This triggers compilation before the dataloader starts streaming from S3,
            # preventing S3 connection timeouts during the long initial compile.
            barrier()
            self._warmup_compile()
            barrier()

            epoch = None
            for epoch in tqdm(list(range(self.start_epoch, self.cfg.epochs)), desc="Train"):
                if self.writer is not None:
                    self.writer.set_step(epoch * self.num_training_steps_per_epoch)

                # Train 1 epoch
                train_stats = self.train_epoch(epoch=epoch)
                log_stats = {
                    **{k: v for k, v in train_stats.items()},
                    "epoch": epoch,
                    "n_parameters": self.n_parameters,
                    "input_tokens_seen_b": (
                        (epoch + 1)
                        * self.num_training_steps_per_epoch
                        * (self.total_batch_size / self.cfg.accum_iter)
                        * self.cfg.num_input_tokens
                        / 1e9
                    ),
                    "target_tokens_seen_b": (
                        (epoch + 1)
                        * self.num_training_steps_per_epoch
                        * (self.total_batch_size / self.cfg.accum_iter)
                        * self.cfg.num_target_tokens
                        / 1e9
                    ),
                    "total_tokens_seen_b": (
                        (epoch + 1)
                        * self.num_training_steps_per_epoch
                        * (self.total_batch_size / self.cfg.accum_iter)
                        * (self.cfg.num_input_tokens + self.cfg.num_target_tokens)
                        / 1e9
                    ),
                }

                # Evaluate if epoch matches evaluation frequency
                if self.cfg.eval_epochs and (
                    (epoch + 1) % self.cfg.eval_epochs == 0 or (epoch + 1) == self.cfg.epochs
                ):
                    eval_stats = self.evaluate()
                    extra_stats = {**{k: v for k, v in eval_stats.items()}}
                    log_stats.update(extra_stats)

                    if self.best_loss > eval_stats["[Eval]loss"]:
                        logger.info("New best!")
                        self.best_loss = eval_stats["[Eval]loss"]

                    # Report to Optuna for pruning (if using Optuna)
                    if hasattr(self, "optuna_callback") and self.optuna_callback is not None:
                        should_prune = self.optuna_callback.report(epoch, eval_stats["[Eval]loss"])
                        if should_prune:
                            logger.info(f"Trial pruned at epoch {epoch}")
                            if self.writer is not None:
                                self.writer.finish()
                            try:
                                torch._dynamo.reset()  # clear compile caches/guards
                            except Exception:
                                pass
                            raise optuna.exceptions.TrialPruned()

                    del eval_stats, extra_stats

                # Save model if epoch matches saving frequency
                if self.cfg.save_model:
                    logger.info(f"Saving model")
                    if self.cfg.save_epochs and (epoch + 1) % self.cfg.save_epochs == 0:
                        self.save_model(epoch, is_best=False, save_to_epoch=True)
                    else:
                        self.save_model(epoch, is_best=False)

                # Update wandb logger if it exists
                if self.writer is not None:
                    self.writer.update(log_stats)

                # Save log file in txt format
                if is_main_process():
                    with open("log.txt", mode="a", encoding="utf-8") as f:
                        f.write(json.dumps(log_stats) + "\n")

                del train_stats, log_stats

            # Save model after all training epochs
            if self.cfg.save_model:
                self.save_model(epoch)

            # Print total training time in this run (may be resumed)
            total_time = time() - start_time
            total_time_str = str(datetime.timedelta(seconds=int(total_time)))
            logger.info("Training time {}".format(total_time_str))

            if self.writer is not None:
                self.writer.finish()

            try:
                torch._dynamo.reset()  # clear compile caches/guards
            except Exception:
                pass

    def train_epoch(self, epoch: int):
        assert self.optimizer is not None
        self.model.train()
        if self.cfg.frozen_model_epochs > 0 and epoch < self.cfg.frozen_model_epochs:
            logger.info("Freezing some model parameters")
            if self.cfg.frozen_embedding_domain is None:
                if isinstance(self.model, torch.nn.parallel.DistributedDataParallel):
                    self.model.module.freeze_shared_params()  # type: ignore
                else:
                    self.model.freeze_shared_params()
            else:
                if isinstance(self.model, torch.nn.parallel.DistributedDataParallel):
                    self.model.module.freeze_params_except_specific_embeddings(
                        self.cfg.frozen_embedding_domain
                    )  # type: ignore
                else:
                    self.model.freeze_params_except_specific_embeddings(
                        self.cfg.frozen_embedding_domain
                    )
        else:
            if isinstance(self.model, torch.nn.parallel.DistributedDataParallel):
                self.model.module.unfreeze_all()  # type: ignore
            else:
                self.model.unfreeze_all()

        metric_logger = MetricLogger(delimiter="  ")
        metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.6f}"))
        metric_logger.add_meter("min_lr", SmoothedValue(window_size=1, fmt="{value:.6f}"))
        header = "Epoch: [{}]".format(epoch)
        print_freq = 10

        start_steps = epoch * self.num_training_steps_per_epoch

        steps_per_mfu_log = self.cfg.accum_iter * 2
        min_smoothed_mfu_log = 50
        if steps_per_mfu_log < min_smoothed_mfu_log:
            factor = min_smoothed_mfu_log // steps_per_mfu_log
            steps_per_mfu_log = steps_per_mfu_log * (factor + 1)

        # muP coord check things
        mup_cc_max_steps, mup_cc_steps, mup_cc_values = None, None, None
        if (
            self.cfg.model.mup_settings is not None
            and self.cfg.model.mup_settings.get("use_mup", False)
            and self.cfg.model.mup_settings.get("do_coord_check", False)
        ):
            mup_cc_max_steps = 10
            mup_cc_steps = 1

            def hook(module, input, output, key):
                with torch.no_grad():
                    metric_logger.update(**{f"cc_{key}": output.abs().mean().item()})

            cc_fields = ["token_emb", "attn", "mlp", "to_logits"]
            mup_cc_values = {key: [] for key in cc_fields}
            coord_check_handles = []
            for module_name, module in self.unwrap_model(self.model).named_modules():
                for key in mup_cc_values.keys():
                    if module_name.endswith(key):
                        coord_check_handles.append(
                            module.register_forward_hook(partial(hook, key=key))
                        )

        # Specific function timings
        data_load_time = timepkg.perf_counter()
        for step, x in enumerate(
            metric_logger.log_every(
                self.train_dataloader,
                print_freq,
                iter_len=self.num_training_steps_per_epoch,
                header=header,
            )
        ):
            if self.cfg.profile_model:
                load_time = timepkg.perf_counter() - data_load_time
                metric_logger.update(dataloader_sec=load_time)

            # Assign learning rate & weight decay for each step
            it = start_steps + step  # global training iteration
            record_iter(it, x)

            update_grad = (step + 1) % self.cfg.accum_iter == 0

            if step % self.cfg.accum_iter == 0:
                if self.lr_schedule_values is not None or self.wd_schedule_values is not None:
                    for i, param_group in enumerate(self.optimizer.param_groups):
                        if self.lr_schedule_values is not None:
                            param_group["lr"] = (
                                self.lr_schedule_values[it] * param_group["lr_scale"]
                            )
                        if self.wd_schedule_values is not None and param_group["weight_decay"] > 0:
                            param_group["weight_decay"] = self.wd_schedule_values[it]

            mod_dict = self.move_sample_to_device(x)

            # Only sync if we update grad (for accum_iter)
            # See https://muellerzr.github.io/blog/gradient_accumulation.html
            sync_context = nullcontext()
            if not update_grad and hasattr(self.model, "no_sync"):
                sync_context = self.model.no_sync()  # type: ignore
            with sync_context:

                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.dtype,
                    enabled=self.dtype != torch.float32,
                ):
                    fwd_pass_time = timepkg.perf_counter()
                    loss, mod_loss = self.model(mod_dict)
                    if self.cfg.profile_model:
                        fwd_pass = timepkg.perf_counter() - fwd_pass_time
                        metric_logger.update(fwd_pass_sec=fwd_pass)

                    loss_value = loss.item()
                    mod_loss_values = {f"{mod}_loss": l.item() for mod, l in mod_loss.items()}

                if not math.isfinite(loss_value):
                    torch.save(mod_dict, "debug_mod_dict.pt")
                    logger.critical(f"Loss is {loss_value}, stopping training", file=sys.stderr)
                    sys.exit(1)

                del x, mod_dict

                bwd_pass_time = timepkg.perf_counter()
                loss = loss / self.cfg.accum_iter
                grad_norm = self.scaler(
                    loss,
                    self.optimizer,
                    clip_grad=self.cfg.clip_grad,
                    skip_grad=self.cfg.skip_grad,
                    parameters=self.model.parameters(),
                    compute_grad_norm=self.cfg.compute_grad_norm,
                    update_grad=update_grad,
                )
                if update_grad:
                    self.optimizer.zero_grad()

                if self.dtype == torch.float16:
                    loss_scale_value = self.scaler.state_dict()["scale"]
                else:
                    loss_scale_value = None

                if self.cfg.profile_model:
                    bwd_pass = timepkg.perf_counter() - bwd_pass_time
                    metric_logger.update(bwd_pass_sec=bwd_pass)

            torch.cuda.synchronize()

            metric_logger.update(loss=loss_value)
            metric_logger.update(**mod_loss_values)
            if self.dtype == torch.float16:
                metric_logger.update(loss_scale=loss_scale_value)
            min_lr = 1.0
            max_lr = 0.0
            for group in self.optimizer.param_groups:
                min_lr = min(min_lr, group["lr"])
                max_lr = max(max_lr, group["lr"])

            metric_logger.update(lr=max_lr)
            metric_logger.update(min_lr=min_lr)
            weight_decay_value = None
            for group in self.optimizer.param_groups:
                if group["weight_decay"] > 0:
                    weight_decay_value = group["weight_decay"]
            metric_logger.update(weight_decay=weight_decay_value)
            metric_logger.update(grad_norm=grad_norm)

            # MFU Logging
            if torch.cuda.is_available():
                device_type = torch.cuda.get_device_name(self.device)
                theory_flops_per_second = GPU_FLOPS[device_type][self.dtype]
                model_flops_per_tok = self.unwrap_model(self.model).flops_per_token  # type: ignore
                tokens_per_step = (
                    self.cfg.num_input_tokens + self.cfg.num_target_tokens
                ) * self.cfg.batch_size

                if getattr(self, "mfu_time", None) is None:
                    self.mfu_time = timepkg.perf_counter()
                else:
                    assert self.mfu_time is not None
                    step_time_secs = timepkg.perf_counter() - self.mfu_time
                    tokens_per_second = tokens_per_step / step_time_secs
                    # As a percentage
                    mfu = model_flops_per_tok * tokens_per_second / theory_flops_per_second * 100
                    metric_logger.update(mfu=mfu)
                    self.mfu_time = timepkg.perf_counter()

                if getattr(self, "smoothed_mfu_time", None) is None:
                    self.smoothed_mfu_time = timepkg.perf_counter()
                    self.smoothed_mfu_step = 0
                else:
                    if self.smoothed_mfu_step % steps_per_mfu_log == 0:
                        assert self.smoothed_mfu_time is not None
                        smoothed_step_time_secs = timepkg.perf_counter() - self.smoothed_mfu_time
                        smoothed_tokens_per_second = (
                            steps_per_mfu_log * tokens_per_step / smoothed_step_time_secs
                        )
                        # As a percentage
                        smoothed_mfu = (
                            model_flops_per_tok
                            * smoothed_tokens_per_second
                            / theory_flops_per_second
                            * 100
                        )
                        metric_logger.update(smoothed_mfu=smoothed_mfu)
                        self.smoothed_mfu_time = timepkg.perf_counter()
                self.smoothed_mfu_step += 1

            # muP coord check step update
            if mup_cc_max_steps is not None and update_grad:
                assert isinstance(mup_cc_values, dict) and mup_cc_steps is not None
                for k in mup_cc_values.keys():
                    mup_cc_values[k].append(metric_logger.meters[f"cc_{k}"].global_avg)
                    metric_logger.meters[f"cc_{k}"].reset()
                mup_cc_steps += 1
                if mup_cc_steps > mup_cc_max_steps:
                    # Dump values as csv and exit
                    if is_main_process():
                        with open(
                            f"cc_values_{self.cfg.model.mup_settings.get('width_multiplier', 1)}.csv",
                            "w",
                        ) as f:
                            f.write("step," + ",".join(mup_cc_values.keys()) + "\n")
                            for i in range(len(mup_cc_values[list(mup_cc_values.keys())[0]])):
                                f.write(
                                    f"{i},"
                                    + ",".join(
                                        str(mup_cc_values[k][i]) for k in mup_cc_values.keys()
                                    )
                                    + "\n"
                                )
                    logger.success(f"muP coord check complete, ending training early")
                    safe_exit()

            if self.writer is not None:
                self.writer.update({
                    "loss": loss_value,
                    "lr": max_lr,
                    "weight_decay": weight_decay_value,
                    "grad_norm": grad_norm,
                })
                self.writer.update(mod_loss_values)

                if self.total_batch_size is not None:
                    self.writer.update({
                        "input_tokens_seen_b": (
                            it
                            * (self.total_batch_size / self.cfg.accum_iter)
                            * self.cfg.num_input_tokens
                            / 1e9
                        ),
                        "target_tokens_seen_b": (
                            it
                            * (self.total_batch_size / self.cfg.accum_iter)
                            * self.cfg.num_target_tokens
                            / 1e9
                        ),
                        "total_tokens_seen_b": (
                            it
                            * (self.total_batch_size / self.cfg.accum_iter)
                            * (self.cfg.num_input_tokens + self.cfg.num_target_tokens)
                            / 1e9
                        ),
                    })

                self.writer.set_step()

            # Clean memory explicitly
            del loss, mod_loss, loss_value, grad_norm, mod_loss_values

            data_load_time = timepkg.perf_counter()

        metric_logger.synchronize_between_processes()
        logger.info("Averaged stats:", metric_logger)
        torch.cuda.empty_cache()

        self.mfu_time, self.smoothed_mfu_time, self.smoothed_mfu_step = None, None, 0

        output = {"[Epoch] " + k: meter.global_avg for k, meter in metric_logger.meters.items()}

        del metric_logger

        return output

    @torch.no_grad()
    def _run_evaluation_loop(self, dataloader, prefix="[Eval]"):
        metric_logger = MetricLogger(delimiter="  ")
        header = prefix

        # switch to evaluation mode
        self.model.eval()

        print_freq = 10
        if isinstance(dataloader, Sized):
            iter_len = len(dataloader)
        else:
            iter_len = -1

        for x in metric_logger.log_every(
            dataloader,
            print_freq,
            iter_len=iter_len,
            header=header,
        ):
            mod_dict = self.move_sample_to_device(x)

            with torch.autocast(
                device_type=self.device.type,
                dtype=self.dtype,
                enabled=self.dtype != torch.float32,
            ):
                loss, mod_loss = self.model(mod_dict)

                loss_value = loss.item()
                mod_loss_values = {f"{mod}_loss": l.item() for mod, l in mod_loss.items()}

            metric_logger.update(loss=loss_value)
            metric_logger.update(**mod_loss_values)

        # gather the stats from all processes
        metric_logger.synchronize_between_processes()
        logger.info(f"Eval averaged stats ({prefix}):", metric_logger)
        torch.cuda.empty_cache()

        return {prefix + k: meter.global_avg for k, meter in metric_logger.meters.items()}

    @torch.no_grad()
    def evaluate(self, prefix="[Eval]"):
        results = {}

        if self.cfg.get("test_dataloader_list"):
            if not hasattr(self, "test_dataloaders_map"):
                self.test_dataloaders_map = []

                # Add the default/normal test dataloader first
                modality_config_source = self.cfg.get("eval_modalities", self.cfg)
                modality_info = modality_config_source.modality_info

                default_loader = instantiate(
                    self.cfg.test_dataloader,
                    epoch_size=self.cfg.test_epoch_size,
                    partition="test",
                    modality_info=modality_info,
                )
                self.test_dataloaders_map.append(("", default_loader))

                # Add dataloaders from the list. Each item.test_dataloader is a single
                # (possibly mixture) loader config — to evaluate against an N-dataset
                # mixture, point its `_target_` at `build_mixture_dataloader` and list
                # the constituent datasets in `data_iters`.
                for item in self.cfg.test_dataloader_list:
                    p = item.prefix
                    loader_cfg = item.test_dataloader
                    item_modality_info = loader_cfg.get("modality_info")
                    loader = instantiate(
                        loader_cfg,
                        epoch_size=self.cfg.test_epoch_size,
                        partition="test",
                        modality_info=item_modality_info,
                    )
                    self.test_dataloaders_map.append((p, loader))

            for sub_prefix, loader in self.test_dataloaders_map:
                if sub_prefix:
                    full_prefix = f"{prefix}{sub_prefix}_"
                else:
                    full_prefix = prefix
                results.update(self._run_evaluation_loop(loader, full_prefix))

        else:
            if not hasattr(self, "test_dataloader"):

                # Use eval_modalities if available, otherwise fallback to the root config.
                # In both cases we need to access the .modality_info attribute.
                modality_config_source = self.cfg.get("eval_modalities", self.cfg)
                modality_info = modality_config_source.modality_info

                self.test_dataloader = instantiate(
                    self.cfg.test_dataloader,
                    epoch_size=self.cfg.test_epoch_size,
                    partition="test",
                    modality_info=modality_info,
                )
            results.update(self._run_evaluation_loop(self.test_dataloader, prefix))

        return results

    def _broadcast_model_from_rank0(self) -> None:
        """Broadcast model params/buffers from rank 0 so all ranks agree.

        BaseTrainer seeds with `cfg.seed + rank`, so freshly-initialized
        parameters differ per rank. After a `load_state_dict(strict=False)`
        with missing keys (e.g. a checkpoint that doesn't cover a newly
        added modality's embedding), those keys retain per-rank random init.
        Without this broadcast, FSDP2's `fully_shard` would slice
        rank-divergent values into a single sharded tensor.
        """
        if not is_dist_avail_and_initialized():
            return
        for tensor in self.model.parameters():
            dist.broadcast(tensor.data, src=0)
        for tensor in self.model.buffers():
            dist.broadcast(tensor.data, src=0)

    def _resolve_dcp_ckpt_dir(self, pretrained_model_path: Optional[str]) -> Optional[str]:
        """Return the directory to load DCP from, or None if path is not a dir.

        Mirrors load_model's `…/last` auto-increment: a path ending in `last`
        resolves to the highest-numbered `last_NNNN` sibling.
        """
        if not pretrained_model_path:
            return None
        if pretrained_model_path.endswith("last"):
            parent_dir = os.path.dirname(pretrained_model_path)
            if not os.path.isdir(parent_dir):
                return None
            last_dirs = sorted(d for d in os.listdir(parent_dir) if d.startswith("last"))
            if not last_dirs:
                return None
            candidate = os.path.join(parent_dir, last_dirs[-1])
            return candidate if os.path.isdir(candidate) else None
        return pretrained_model_path if os.path.isdir(pretrained_model_path) else None

    def _is_fsdp2_dcp_dir(self, ckpt_dir: str) -> bool:
        """True iff ckpt_dir matches the layout written by save_model."""
        model_subdir = os.path.join(ckpt_dir, "model")
        if not os.path.isdir(model_subdir):
            return False
        return os.path.exists(os.path.join(model_subdir, ".metadata"))

    def _load_fsdp2_dcp_as_state_dict(self, ckpt_dir: str) -> dict:
        """Convert an FSDP2 DCP model checkpoint into an unsharded state dict.

        Builds a throwaway FSDP2-wrapped copy of self.model that mirrors the
        live wrapping (mesh, mp_policy, reshard_after_forward — stashed during
        __init__), runs dcp.load with a partial-load planner so keys present
        in the live model but missing from the checkpoint (e.g. embeddings
        for new modalities) don't error, then extracts a CPU-offloaded full
        state dict. The temp model is destroyed before the live model is
        moved to GPU so peak GPU memory matches the original flow.
        """
        if DefaultLoadPlanner is None:
            raise RuntimeError(
                "DefaultLoadPlanner unavailable in this PyTorch version; cannot "
                "convert FSDP2 DCP checkpoints with potentially-missing keys."
            )

        tmp_model: torch.nn.Module = instantiate(self.cfg.model)
        if torch.cuda.is_available():
            tmp_model = tmp_model.to(torch.cuda.current_device())

        fsdp_transformer_blocks = (Block, DecoderBlock, CrossAttentionBlock)
        for submodule in tmp_model.modules():
            if isinstance(submodule, fsdp_transformer_blocks):
                fully_shard(
                    submodule,
                    mesh=self._fsdp_mesh,
                    mp_policy=self._mp_policy,
                    reshard_after_forward=self._reshard_after_forward,
                )
        fully_shard(
            tmp_model,
            mesh=self._fsdp_mesh,
            mp_policy=self._mp_policy,
            reshard_after_forward=self._reshard_after_forward,
        )

        model_subdir = os.path.join(ckpt_dir, "model")
        model_sd = get_model_state_dict(
            tmp_model, options=StateDictOptions(full_state_dict=False)
        )
        dcp.load(
            model_sd,
            storage_reader=FileSystemReader(model_subdir),
            planner=DefaultLoadPlanner(allow_partial_load=True),
        )
        set_model_state_dict(
            tmp_model,
            model_state_dict=model_sd,
            options=StateDictOptions(full_state_dict=False),
        )

        full_sd = get_model_state_dict(
            tmp_model,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )

        del tmp_model, model_sd
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return full_sd

    def load_nonfsdp_model(self):
        pretrained_model_path = self.cfg.pretrained_model_path

        # FSDP2 DCP-format dirs (saved by save_model on this trainer) are
        # directories, not single files, so the os.path.isfile branch below
        # would otherwise silently skip them. Detect that case, materialize
        # the sharded checkpoint into an unsharded state dict in memory
        # (mirrors slmm.modelling.scripts.clean_fsdp2_ckpt), and feed it
        # through the same load_checkpoint pipeline used for .pth files.
        dcp_ckpt_dir = self._resolve_dcp_ckpt_dir(pretrained_model_path)
        if dcp_ckpt_dir is not None and self._is_fsdp2_dcp_dir(dcp_ckpt_dir):
            logger.info(
                f"start_from_existing: detected FSDP2 DCP checkpoint at {dcp_ckpt_dir}; "
                "converting to an unsharded state dict before loading."
            )
            full_sd = self._load_fsdp2_dcp_as_state_dict(dcp_ckpt_dir)
            incompatible_keys = self.load_checkpoint(checkpoint=full_sd)
            logger.success(
                f"STARTED model from FSDP2 DCP checkpoint {dcp_ckpt_dir}"
            )
            logger.warning(f"with incompatible keys {incompatible_keys}")
            self.start_epoch = 0
            return

        if os.path.isfile(pretrained_model_path) and (
            self.cfg.load_pretrained or self.cfg.start_from_existing
        ):
            checkpoint_file = os.path.abspath(pretrained_model_path)
        else:
            if self.cfg.eval_only and not self.cfg.debug:
                raise FileNotFoundError("Cannot evaluate with untrained model")
            self.start_epoch = 0
            logger.info(
                f"No pretrained model found in {pretrained_model_path}, training from scratch"
            )
            return

        # Check if safetensors, if it is for now assume its a 2D 4M checkpoint
        if pretrained_model_path.endswith(".safetensors"):
            logger.info("Loading safetensors checkpoint. This assumes a 2D 4M checkpoint.")
            logger.warning(
                "This also assumes the training is fresh and not resumed. "
                "Hence, nothing but model weights are loaded."
            )
            ckpt, _ = load_safetensors(pretrained_model_path)

            # Filter optional embedding keys before loading the checkpoint.
            cleaned_checkpoint = {}
            assert isinstance(ckpt, dict)
            for k, v in ckpt.items():
                if "embeddings" in k.split(".")[0]:
                    if self.cfg.fourm_2d_embeddings_to_load is None:
                        continue
                    # If domain is not in the list of embeddings to load, skip it
                    if not any(dom in k for dom in self.cfg.fourm_2d_embeddings_to_load):
                        continue
                cleaned_checkpoint[k] = v

            # Load the checkpoint
            self.load_checkpoint(checkpoint=cleaned_checkpoint)

            logger.success("Loaded model from checkpoint {}".format(self.cfg.pretrained_model_path))
            logger.debug("with keys {}".format(cleaned_checkpoint.keys()))

            self.start_epoch = 0

            return
        elif self.cfg.pretrained_model_path.endswith(
            ".pth"
        ) or self.cfg.pretrained_model_path.endswith(".pt"):
            logger.info("Loading .pth checkpoint. This assumes a 3D-4M checkpoint.")
            # Load to CPU first to avoid triggering CUDA / dynamo lazy init inside
            # the unpickler (which has caused SIGSEGV on torch 2.7 with map_location
            # set directly to a CUDA device). FSDP2 + device_id placement below will
            # move tensors to the correct device.
            checkpoint = torch.load(
                self.cfg.pretrained_model_path, map_location="cpu", weights_only=False
            )
            self.start_epoch = 0

            incompatible_keys = self.load_checkpoint(checkpoint=checkpoint["model"])

            logger.success(
                "STARTED model from checkpoint {}".format(self.cfg.pretrained_model_path)
            )
            logger.warning("with incompatible keys {}".format(incompatible_keys))

            return
        else:
            raise ValueError("Checkpoint should end in '.safetensors' or '.pth'")

    def load_checkpoint(self, checkpoint):
        if isinstance(self.model, torch.nn.parallel.DistributedDataParallel):
            clean_state_dict = {
                "module." + k: v
                for k, v in checkpoint["model"].items()
                if not k.startswith("module.")
            }
            failed_keys = self.model.module.load_state_dict(clean_state_dict, strict=False)
        else:
            clean_state_dict = {k.replace("module.", ""): v for k, v in checkpoint.items()}
            clean_state_dict = self._pad_state_dict_to_live_shapes(clean_state_dict)
            return self.model.load_state_dict(clean_state_dict, strict=False)

    def _pad_state_dict_to_live_shapes(self, ckpt_state_dict):
        """Pad checkpoint tensors that are smaller than the live model's parameters.

        For each key whose checkpoint shape is dim-wise <= the live shape (e.g. a
        text embedding/projection that grew when extra vocab tokens were added),
        copy the old weights into the leading slice of a tensor cloned from the
        live model so the appended positions retain their fresh initialization.
        Keys whose shapes are otherwise incompatible are dropped so that a
        subsequent `load_state_dict(..., strict=False)` does not raise.
        """
        live_state_dict = self.model.state_dict()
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

        for k, os_, ns in resized:
            logger.info(
                f"Resized load: {k} {os_} -> {ns} "
                "(old weights copied into leading slice, new positions kept at init)"
            )
        for k, os_, ns in skipped:
            logger.warning(
                f"Skipping incompatible key {k}: checkpoint shape {os_} "
                f"cannot fit into live shape {ns}"
            )
        return ckpt_state_dict

    def load_model(self):
        # Handle remote checkpoint paths (s3://)
        pretrained_model_path = self.cfg.pretrained_model_path
        # TODO: implement s3:// download for FSDP2 (mirror fm_trainer.load_model).

        ckpt_dir = None
        if pretrained_model_path:
            # If the pretrained path ends in 'last', get the highest incremented last in the path
            if pretrained_model_path.endswith("last"):
                parent_dir = os.path.dirname(pretrained_model_path)
                if os.path.isdir(parent_dir):
                    last_dirs = [d for d in os.listdir(parent_dir) if d.startswith("last")]
                    last_dirs = sorted(last_dirs)
                    if last_dirs:
                        ckpt_dir = os.path.join(parent_dir, last_dirs[-1])
                        assert os.path.isdir(
                            ckpt_dir
                        ), f"Checkpoint directory {ckpt_dir} does not exist"
                        logger.info(f"Found latest 'last' checkpoint: {ckpt_dir}")
            elif os.path.isdir(pretrained_model_path):
                ckpt_dir = pretrained_model_path

        if ckpt_dir is None:
            if self.cfg.eval_only and not self.cfg.debug:
                raise FileNotFoundError("Cannot evaluate with untrained model")
            self.start_epoch = 0
            logger.info("No pretrained model found, training from scratch")
            return

        logger.info(f"Loading checkpoint from {ckpt_dir}")

        # --- 2) Load DCP state on ALL ranks ---
        model_sd, optim_sd = get_state_dict(
            self.model, self.optimizer, options=StateDictOptions(full_state_dict=False)
        )

        dcp.load(model_sd, storage_reader=FileSystemReader(os.path.join(ckpt_dir, "model")))
        dcp.load(optim_sd, storage_reader=FileSystemReader(os.path.join(ckpt_dir, "optimizer")))

        # --- 3) Apply to live model+optimizer ---
        # Must be called before backward() (or after step()).
        missing_unexpected = set_state_dict(
            self.model,
            self.optimizer,
            model_state_dict=model_sd,
            optim_state_dict=optim_sd,
            options=StateDictOptions(full_state_dict=False),
        )

        # --- 4) Load meta.pt (rank0 then broadcast) ---
        meta = None
        if is_main_process():
            meta_path = os.path.join(ckpt_dir, "meta.pt")
            if os.path.exists(meta_path):
                meta = torch.load(meta_path, map_location="cpu", weights_only=False)
        meta_list = [meta]
        dist.broadcast_object_list(meta_list, src=0)
        meta = meta_list[0]

        if meta is not None:
            self.start_epoch = meta.get("epoch", -1) + 1
            if not self.cfg.eval_only:
                rs = meta.get("random_states", None)
                if rs is not None:
                    random.setstate(rs[0])
                    np.random.set_state(rs[1])
                    torch.set_rng_state(rs[2].cpu())
                    if self.device.type == "cuda" and rs[3] is not None:
                        torch.cuda.set_rng_state(rs[3].cpu())

                if self.scaler is not None and "scaler" in meta:
                    try:
                        self.scaler.load_state_dict(meta["scaler"])
                    except Exception as e:
                        logger.warning(f"Could not load scaler state: {e}")
        else:
            self.start_epoch = 0

        logger.success(f"Loaded FSDP2 checkpoint from {ckpt_dir} (epoch {self.start_epoch})")
        logger.warning(f"Missing/unexpected keys: {missing_unexpected}")

    def save_model(
        self,
        epoch: Optional[int] = None,
        step: Optional[int] = None,
        is_best: bool = False,
        save_to_epoch: bool = False,
    ):
        os.makedirs("checkpoints", exist_ok=True)

        if is_best:
            ckpt_dirs = [os.path.join("checkpoints", "best")]
        else:
            ckpt_dirs = [os.path.join("checkpoints", "last")]
            if epoch is not None and save_to_epoch:
                ckpt_dirs.append(os.path.join("checkpoints", f"epoch_{epoch + 1:04d}"))

        # --- 1) Build metadata (rank0 will write it) ---
        meta = {
            "epoch": epoch if epoch is not None else -1,
            "step": (step + 1) if step is not None else None,
            "random_states": (
                random.getstate(),
                np.random.get_state(),
                torch.get_rng_state(),
                (torch.cuda.get_rng_state() if self.device.type == "cuda" else None),
            ),
        }
        if self.scaler is not None:
            meta["scaler"] = self.scaler.state_dict()

        # --- 2) Save DCP state (ALL ranks participate) ---
        # Keep it sharded (recommended for training resume, often reshardable).
        opts = StateDictOptions(full_state_dict=False)

        logger.info("Get state dict")
        # IMPORTANT: model should already be fully_shard'ed; optimizer created on DTensor params.
        model_sd, optim_sd = get_state_dict(self.model, self.optimizer, options=opts)

        for out_dir in ckpt_dirs:
            if "last" in out_dir or "best" in out_dir:
                # Find which one it is
                if "best" in out_dir:
                    ckpt_key = "best"
                else:
                    ckpt_key = "last"

                # Find how many "lasts" we have and increment
                last_dirs = [d for d in os.listdir("checkpoints") if d.startswith(ckpt_key)]
                last_dirs = sorted(last_dirs)
                if last_dirs:
                    last_dir = last_dirs[-1]
                    last_num = int(last_dir.split("_")[-1]) if "_" in last_dir else 0
                else:
                    last_num = 0
                out_dir_tmp = os.path.join("checkpoints", f"{ckpt_key}_{last_num + 1:04d}")
            else:
                out_dir_tmp = out_dir

            barrier()

            if is_main_process():
                os.makedirs(out_dir_tmp, exist_ok=True)

            barrier()

            for sd, sd_type in zip([model_sd, optim_sd], ["model", "optimizer"]):
                out_dir_type = os.path.join(out_dir_tmp, sd_type)
                # Write to temp then atomically replace to avoid half-written checkpoints
                logger.info(f"save state dict to {out_dir_type}")
                dcp.save(sd, storage_writer=FileSystemWriter(os.path.join(out_dir_type)))

                logger.info("at barrier after save")
                barrier()

            logger.info("saving meta")
            # --- 3) Write metadata on rank0 ---
            if is_main_process():
                torch.save(meta, os.path.join(out_dir_tmp, "meta.pt"))

            logger.info("at barrier after meta save")
            barrier()

            # --- 4) Rolling prune: now that the new checkpoint has been
            # written and every rank has barriered past dcp.save / meta.pt,
            # delete prior rolling checkpoints of the same kind so only one
            # "last" (and one "best") survives on disk. epoch_NNNN snapshots
            # are not pruned. Save-then-delete order means a crash mid-save
            # leaves the previous good checkpoint intact.
            if "last" in out_dir or "best" in out_dir:
                ckpt_key = "best" if "best" in out_dir else "last"
                new_basename = os.path.basename(out_dir_tmp)
                if is_main_process():
                    for d in os.listdir("checkpoints"):
                        if not d.startswith(f"{ckpt_key}_") or d == new_basename:
                            continue
                        old_path = os.path.join("checkpoints", d)
                        if not os.path.isdir(old_path):
                            continue
                        try:
                            shutil.rmtree(old_path)
                            logger.info(f"Pruned prior rolling checkpoint: {old_path}")
                        except Exception as e:
                            logger.warning(f"Failed to prune {old_path}: {e}")
                barrier()

    def move_sample_to_device(self, sample):
        return {
            modality: {k: v.to(self.device, non_blocking=True) for k, v in d.items()}
            for modality, d in sample.items()
            if modality in self.cfg.all_domains
        }

    def _warmup_compile(self):
        """Run a dummy forward+backward pass to trigger torch.compile before real data loading.

        This prevents S3 streaming connections from timing out during the long initial
        compilation, which can take 10-30+ minutes for large models.
        """
        if self.cfg.debug:
            return  # No compilation in debug mode

        logger.info("Warming up torch.compile with a dummy batch...")
        warmup_start = time()

        # Grab one real batch from the dataloader to get the correct structure/shapes
        dummy_batch = next(iter(self.train_dataloader))
        dummy_batch = self.move_sample_to_device(dummy_batch)

        # Forward + backward to trigger all compilation paths
        self.model.train()
        assert self.optimizer is not None
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.dtype,
            enabled=self.dtype != torch.float32,
        ):
            loss, _ = self.model(dummy_batch)
        loss.backward()
        self.optimizer.zero_grad()

        del dummy_batch, loss
        torch.cuda.empty_cache()

        warmup_time = time() - warmup_start
        logger.success(f"torch.compile warmup complete in {warmup_time:.1f}s")

    def log_memory_usage(self, step: int = 0, prefix: str = ""):
        """Log current GPU memory usage for monitoring"""
        if torch.cuda.is_available():
            current_memory = torch.cuda.memory_allocated() / 1024**3  # GB
            peak_memory = torch.cuda.max_memory_allocated() / 1024**3  # GB
            reserved_memory = torch.cuda.memory_reserved() / 1024**3  # GB

            logger.info(
                f"{prefix}Step {step} - Current: {current_memory:.2f}GB, "
                f"Peak: {peak_memory:.2f}GB, Reserved: {reserved_memory:.2f}GB"
            )
            return current_memory, peak_memory, reserved_memory
        return 0.0, 0.0, 0.0

    def verify_checkpointing(self):
        """Verify that activation checkpointing is properly applied"""
        checkpointed_modules = []
        for name, module in self.model.named_modules():
            if hasattr(module, "_checkpoint_wrapped") or "CheckpointWrapper" in str(type(module)):
                checkpointed_modules.append(name)

        logger.info(f"Found {len(checkpointed_modules)} checkpointed modules")
        if checkpointed_modules:
            logger.success("Activation checkpointing successfully applied")
            logger.debug(f"Checkpointed modules: {checkpointed_modules[:5]}...")  # Show first 5
            return True
        else:
            logger.warning("No checkpointed modules found")
            return False
