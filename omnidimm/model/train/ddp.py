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
import sys
import time as timepkg
from contextlib import nullcontext
from functools import partial
from time import time
from typing import Dict, Optional

import numpy as np
import optuna
import torch
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from omnidimm.data.shards import build_mixture_dataloader  # noqa: F401  re-exported for legacy callers
from omnidimm.model.checkpoint import load_safetensors
from omnidimm.utils.distributed import (
    get_world_size,
    is_dist_avail_and_initialized,
    is_main_process,
    safe_exit,
)
from omnidimm.utils.logger import MetricLogger, SmoothedValue, WandbLogger
from omnidimm.utils.misc import GPU_FLOPS
from omnidimm.utils.torch_utils import count_parameters, dtype_from_str

from omnidimm.training.base import BaseTrainer


class Trainer(BaseTrainer):
    def __init__(self, cfg: DictConfig, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)

        # Set datatype
        self.dtype = dtype_from_str(self.cfg.dtype)

        # Distributed training variables
        self.num_tasks = get_world_size()

        # Optionally suppress dynamo errors to fall back to eager mode if compilation fails
        # This prevents crashes during evaluation when graph patterns differ from training
        if getattr(self.cfg, "dynamo_suppress_errors", False):
            torch._dynamo.config.suppress_errors = True

        self.model: torch.nn.Module = instantiate(self.cfg.model).to(self.device)
        if self.cfg.get("torch_compile", True) and not self.cfg.debug and not (
            self.cfg.model.mup_settings is not None
            and self.cfg.model.mup_settings.get("use_mup", False)
            and self.cfg.model.mup_settings.get("do_coord_check", False)
        ):
            self.model.compile()  # mode="max-autotune"
            logger.success("Model compiled with torch.compile() successfully")
        else:
            logger.info("Skipping torch.compile() (torch_compile=false, debug, or mup coord_check)")

        self.best_loss = float("inf")
        self.optuna_callback = None

        if cfg.use_wandb and is_main_process():
            self.writer = WandbLogger(cfg)
        else:
            self.writer = None

        if self.cfg.debug:
            torch.autograd.anomaly_mode.set_detect_anomaly(True)

    def train(self):
        if self.start_epoch < self.cfg.epochs:
            logger.info(
                f"Start training for {self.cfg.epochs} epochs from {self.start_epoch} epoch"
            )
            start_time = time()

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
                }

                self.log_token_stats(log_stats=log_stats, epoch=epoch)

                # Evaluate if epoch matches evaluation frequency
                if self.cfg.eval_epochs and (
                    (epoch + 1) % self.cfg.eval_epochs == 0 or (epoch + 1) == self.cfg.epochs
                ):
                    eval_stats = self.evaluate()
                    extra_stats = {**{k: v for k, v in eval_stats.items()}}
                    log_stats.update(extra_stats)

                    if is_main_process() and self.best_loss > eval_stats["[Eval]loss"]:
                        logger.info("New best!")
                        self.save_model(epoch, is_best=True)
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
                    if self.cfg.save_epochs and (epoch + 1) % self.cfg.save_epochs == 0:
                        if is_main_process():
                            self.save_model(epoch, is_best=False, save_to_epoch=True)
                    else:
                        if is_main_process():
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
                if is_main_process():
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
        logger.trace(f"Model = {self.model}")
        logger.info(f"Number of params: {self.n_parameters / 1e6:_} M")

        # Training-only state — skip the train_dataloader build (and the
        # optimizer/scheduler/scaler that depend on it) when running under
        # `eval_only=true`. The `evaluate()` path lazily builds the
        # test_dataloader when first read; nothing in eval reads any of
        # the attributes set below.
        if not self.cfg.eval_only:
            self.train_dataloader = instantiate(self.cfg.train_dataloader)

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

        self.load_model()

        logger.trace(OmegaConf.to_yaml(self.cfg))

        if is_dist_avail_and_initialized():
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[self.cfg.distributed.local_rank],
                find_unused_parameters=self.cfg.distributed.find_unused_parameters,
            )

    def train_epoch(self, epoch: int):
        self.model.train()
        self.model_freezing(epoch=epoch)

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
            with nullcontext() if update_grad else self.model.no_sync():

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
                    assert self.optimizer is not None
                    self.optimizer.zero_grad()

                loss_scale_value = (
                    self.scaler.state_dict()["scale"] if self.dtype == torch.float16 else None
                )

                if self.cfg.profile_model:
                    bwd_pass = timepkg.perf_counter() - bwd_pass_time
                    metric_logger.update(bwd_pass_sec=bwd_pass)

            torch.cuda.synchronize()

            metric_logger.update(loss=loss_value)
            metric_logger.update(**mod_loss_values)
            if self.dtype == torch.float16:
                metric_logger.update(loss_scale=loss_scale_value)

            min_lr, max_lr = self.get_optimizer_min_max_lr()
            metric_logger.update(lr=max_lr)
            metric_logger.update(min_lr=min_lr)

            weight_decay_value = None
            assert self.optimizer is not None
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

        if self.device.type == "cuda":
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

        if "test_epoch_size" in self.cfg and self.cfg.test_epoch_size > 0:
            num_test_steps_per_epoch = self.cfg.test_epoch_size // (
                self.cfg.batch_size * self.num_tasks
            )
        else:
            num_test_steps_per_epoch = -1

        # Hard cap on eval batches — the dataloader's `epoch_size` cap
        # integer-divides through `with_epoch()` and silently becomes 0
        # when set to a small value. `+max_eval_batches=N` is honored
        # here as a forced break, so smoke tests can iterate just a
        # handful of batches without writing a custom eval entry-point.
        max_eval_batches = self.cfg.get("max_eval_batches", -1)

        for batch_idx, x in enumerate(metric_logger.log_every(
            dataloader,
            print_freq,
            iter_len=num_test_steps_per_epoch,
            header=header,
        )):
            if max_eval_batches > 0 and batch_idx >= max_eval_batches:
                break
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

        if self.device.type == "cuda":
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
                    full_prefix = f"{prefix}{sub_prefix}/"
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

    def load_model(self):
        # Handle remote checkpoint paths (s3://)
        pretrained_model_path = self.cfg.pretrained_model_path
        if pretrained_model_path and pretrained_model_path.startswith("s3://"):
            from omnidimm.utils.s3_utils import download_checkpoint

            local_path = os.path.join("/tmp", os.path.basename(pretrained_model_path))
            logger.info(f"Downloading checkpoint from {pretrained_model_path} to {local_path}")
            try:
                download_checkpoint(pretrained_model_path, local_path)
                pretrained_model_path = local_path
            except Exception as e:
                logger.error(f"Failed to download checkpoint: {e}")
                if self.cfg.eval_only:
                    raise
                self.start_epoch = 0
                logger.info("Could not download checkpoint, training from scratch")
                return

        # Load last model
        if pretrained_model_path and os.path.isfile(pretrained_model_path) and (
            self.cfg.load_pretrained or self.cfg.start_from_existing
        ):
            checkpoint_file = os.path.abspath(pretrained_model_path)
        else:
            if self.cfg.eval_only and not self.cfg.debug:
                raise FileNotFoundError("Cannot evaluate with untrained model")
            self.start_epoch = 0
            logger.info("No pretrained model found, training from scratch")
            return

        if self.cfg.start_from_existing:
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

                logger.success(
                    "Loaded model from checkpoint {}".format(self.cfg.pretrained_model_path)
                )
                logger.debug("with keys {}".format(cleaned_checkpoint.keys()))

                self.start_epoch = 0

                return
            elif self.cfg.pretrained_model_path.endswith(".pth"):
                logger.info("Loading .pth checkpoint. This assumes a 3D-4M checkpoint.")
                checkpoint = torch.load(
                    self.cfg.pretrained_model_path, map_location=self.device, weights_only=False
                )
                self.start_epoch = 0

                incompatible_keys = self.load_checkpoint(checkpoint=checkpoint["model"])

                logger.success(
                    "STARTED model from checkpoint {}".format(self.cfg.pretrained_model_path)
                )
                logger.warning("with incompatible keys {}".format(incompatible_keys))

                return

        checkpoint = torch.load(checkpoint_file, map_location=self.device, weights_only=False)
        self.start_epoch = checkpoint["epoch"] + 1
        random.setstate(checkpoint["random_states"][0])
        np.random.set_state(checkpoint["random_states"][1])
        torch.set_rng_state(checkpoint["random_states"][2].cpu())
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(checkpoint["random_states"][3].cpu())

        self.load_checkpoint(checkpoint=checkpoint["model"])

        self.load_train_states(checkpoint=checkpoint)

        logger.success(
            f"Loaded model from checkpoint {checkpoint_file} from epoch {self.start_epoch}"
        )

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
            return self.model.load_state_dict(clean_state_dict, strict=False)

    def load_train_states(self, checkpoint):
        self.start_epoch = checkpoint["epoch"] + 1

        if not self.cfg.eval_only:
            random.setstate(checkpoint["random_states"][0])
            np.random.set_state(checkpoint["random_states"][1])
            torch.set_rng_state(checkpoint["random_states"][2].cpu())

            if self.device.type == "cuda":
                torch.cuda.set_rng_state(checkpoint["random_states"][3].cpu())
            if self.optimizer is not None and "optimizer" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer"])

            if self.scaler is not None and "scaler" in checkpoint:
                try:
                    self.scaler.load_state_dict(checkpoint["scaler"])
                except Exception as e:
                    logger.warning(f"Could not load scaler state: {e}")

    def save_model(
        self,
        epoch: Optional[int] = None,
        step: Optional[int] = None,
        is_best=False,
        save_to_epoch=False,
    ):
        os.makedirs("checkpoints", exist_ok=True)
        if is_best:
            model_path_list = [os.path.join("checkpoints", "best.pth")]
        else:
            model_path_list = [os.path.join("checkpoints", "last.pth")]
            if epoch is not None and save_to_epoch:
                model_path_list.append(os.path.join("checkpoints", f"epoch_{epoch + 1:04d}.pth"))

        if is_main_process():
            state_dict = {
                "epoch": epoch if epoch is not None else -1,
                "random_states": (
                    random.getstate(),
                    np.random.get_state(),
                    torch.get_rng_state(),
                    (torch.cuda.get_rng_state() if self.device.type == "cuda" else None),
                ),
                "model": self.model.state_dict(),
            }
            if self.optimizer is not None:
                state_dict["optimizer"] = self.optimizer.state_dict()
            if step is not None:
                state_dict["step"] = step + 1
            if self.scaler is not None:
                state_dict["scaler"] = self.scaler.state_dict()
            for model_path in model_path_list:
                torch.save(state_dict, model_path)

                # Upload to remote storage if configured
                # Construct path from base + wandb_run_name
                checkpoint_remote_base = getattr(self.cfg, "checkpoint_remote_base", None)
                wandb_run_name = getattr(self.cfg, "wandb_run_name", None)
                if checkpoint_remote_base and wandb_run_name:
                    from omnidimm.utils.s3_utils import upload_checkpoint

                    remote_path = os.path.join(
                        checkpoint_remote_base,
                        "pretraining",
                        wandb_run_name,
                        "checkpoints",
                        os.path.basename(model_path),
                    )
                    try:
                        upload_checkpoint(model_path, remote_path)
                    except Exception as e:
                        logger.error(f"Failed to upload checkpoint to {remote_path}: {e}")

    def move_sample_to_device(self, sample):
        return {
            modality: {k: v.to(self.device, non_blocking=True) for k, v in d.items()}
            for modality, d in sample.items()
            if modality in self.cfg.all_domains
        }

    def log_token_stats(self, log_stats: Dict, epoch: int):
        if self.total_batch_size is not None:

            if self.cfg.num_input_tokens is not None:
                log_stats["input_tokens_seen_b"] = (
                    (epoch + 1)
                    * self.num_training_steps_per_epoch
                    * (self.total_batch_size / self.cfg.accum_iter)
                    * self.cfg.num_input_tokens
                    / 1e9
                )
            if self.cfg.num_target_tokens is not None:
                log_stats["target_tokens_seen_b"] = (
                    (epoch + 1)
                    * self.num_training_steps_per_epoch
                    * (self.total_batch_size / self.cfg.accum_iter)
                    * self.cfg.num_target_tokens
                    / 1e9
                )
            if self.cfg.num_input_tokens is not None and self.cfg.num_target_tokens is not None:
                log_stats["total_tokens_seen_b"] = (
                    (
                        (epoch + 1)
                        * self.num_training_steps_per_epoch
                        * (self.total_batch_size / self.cfg.accum_iter)
                        * (self.cfg.num_input_tokens + self.cfg.num_target_tokens)
                        / 1e9
                    ),
                )

    def model_freezing(self, epoch: int):
        model = (
            self.model.module
            if isinstance(self.model, torch.nn.parallel.DistributedDataParallel)
            else self.model
        )
        if self.cfg.frozen_model_epochs > 0:
            # The model will be frozen for some epochs
            # Now check if we are in the frozen or unfrozen regime
            if epoch < self.cfg.frozen_model_epochs:
                logger.info("Freezing some model parameters")
                if self.cfg.frozen_embedding_domain is None:
                    model.freeze_shared_params()
                else:
                    model.freeze_params_except_specific_embeddings(self.cfg.frozen_embedding_domain)
            else:
                model.unfreeze_all()

    def log_train_stats(
        self, loss_value, max_lr, weight_decay_value, grad_norm, mod_loss_values, it
    ):
        if self.writer is not None:
            self.writer.update({
                "loss": loss_value,
                "lr": max_lr,
                "weight_decay": weight_decay_value,
                "grad_norm": grad_norm,
            })
            self.writer.update(mod_loss_values)

            if (
                self.total_batch_size is not None
                and self.cfg.num_input_tokens is not None
                and self.cfg.num_target_tokens is not None
            ):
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

    def update_param_groups(self, step: int, it: int):
        if step % self.cfg.accum_iter == 0:
            if self.lr_schedule_values is not None or self.wd_schedule_values is not None:
                assert self.optimizer is not None
                for param_group in self.optimizer.param_groups:
                    if self.lr_schedule_values is not None:
                        param_group["lr"] = self.lr_schedule_values[it] * param_group["lr_scale"]
                    if self.wd_schedule_values is not None and param_group["weight_decay"] > 0:
                        param_group["weight_decay"] = self.wd_schedule_values[it]

    def get_optimizer_min_max_lr(self):
        min_lr = math.inf
        max_lr = -math.inf
        assert self.optimizer is not None
        for group in self.optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])
        return min_lr, max_lr
