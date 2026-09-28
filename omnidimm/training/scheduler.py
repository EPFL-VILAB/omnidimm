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
"""
Define scheduler.

Code adapted from:
https://github.com/apple/ml-4m/blob/main/run_training_4m.py
https://github.com/apple/ml-4m/blob/main/fourm/utils/scheduler.py
"""

from typing import Optional

import numpy as np
from loguru import logger
from omegaconf import DictConfig
from torch.optim.optimizer import Optimizer


def get_fm_scheduler(
    weight_decay_end: Optional[float],
    schedule_weight_decay: bool,
    epochs: int,
    scheduler: str,
    min_base_lr: float,
    cooldown: DictConfig,
    frozen: DictConfig,
    warmup: DictConfig,
    total_batch_size: int,
    num_training_steps_per_epoch: int,
    optimizer: Optimizer,
    power_lines_wd_scaling: bool = True,
    cooldown_wd: bool = True,
    wd_cooldown_type: str = "linear",
    num_tokens: Optional[int] = None,
    model_size: Optional[int] = None,
    max_wd: float = 0.4,
    c_tau: float = 1.084,  # Values from power lines paper
    m_tau: float = -0.52,
    init_data_seen: int = 0,
):
    lr = [group["lr"] for group in optimizer.param_groups][0]
    # This is expected to be scaled in the config file e.g. by batch size / 256
    min_lr = min_base_lr

    # This assumes weight decay is the same for all param groups with decay e.g. max or 0 decay
    # This is safe because we were assuming that anyway
    # We do this because the decay can be changed in the optimizer definition,
    # and we want to keep those changes
    weight_decay = max([group["weight_decay"] for group in optimizer.param_groups])

    assert isinstance(weight_decay, float)

    # LR and WD schedules
    if weight_decay_end is None:
        weight_decay_end = weight_decay

    if frozen.epochs:
        frozen_model_lr = frozen.base_lr * total_batch_size / 256
        frozen_lr_schedule_values = constant_scheduler(
            frozen_model_lr, frozen.epochs, num_training_steps_per_epoch
        )
        frozen_wd_schedule_values = constant_scheduler(
            weight_decay, frozen.epochs, num_training_steps_per_epoch
        )
        main_schedule_epochs = epochs - frozen.epochs
    else:
        frozen_lr_schedule_values = np.array([])
        frozen_wd_schedule_values = np.array([])
        main_schedule_epochs = epochs

    if scheduler == "cosine":
        logger.info("Min LR = %.8f" % min_lr)
        main_lr_schedule_values = cosine_scheduler(
            name="main_lr_schedule",
            base_value=lr,
            final_value=min_lr,
            epochs=main_schedule_epochs,
            niter_per_ep=num_training_steps_per_epoch,
            warmup_epochs=warmup.epochs,
            warmup_steps=warmup.steps,
        )
        wd_schedule_values = cosine_scheduler(
            name="wd_schedule",
            base_value=weight_decay,
            final_value=weight_decay_end,
            epochs=main_schedule_epochs,
            niter_per_ep=num_training_steps_per_epoch,
        )
    elif "inverse_sqrt" in scheduler:
        logger.info("Min LR = %.8f" % min_lr)
        try:
            timescale = int(scheduler.split("-")[-1])
        except ValueError:
            timescale = 10_000
        main_lr_schedule_values = inverse_sqrt_scheduler(
            lr,
            min_lr,
            main_schedule_epochs,
            num_training_steps_per_epoch,
            warmup_epochs=warmup.epochs,
            warmup_steps=warmup.steps,
            cooldown_epochs=cooldown.epochs,
            cooldown_steps=cooldown.steps,
            timescale=timescale,
        )
        wd_schedule_values = inverse_sqrt_scheduler(
            weight_decay,
            weight_decay_end,
            main_schedule_epochs,
            num_training_steps_per_epoch,
            cooldown_epochs=cooldown.epochs,
            cooldown_steps=cooldown.steps,
            timescale=timescale,
        )
    elif "wsd_1minussqrtd" in scheduler:
        main_lr_schedule_values = wsd_one_minus_sqrt_scheduler(
            name="main_lr_schedule",
            base_value=lr,
            epochs=main_schedule_epochs,
            niter_per_ep=num_training_steps_per_epoch,
            warmup_epochs=warmup.epochs,
            warmup_steps=warmup.steps,
            cooldown_epochs=cooldown.epochs,
            cooldown_steps=cooldown.steps,
        )
        wd_schedule_values = wsd_one_minus_sqrt_scheduler(
            name="wd_schedule",
            base_value=weight_decay,
            epochs=main_schedule_epochs,
            niter_per_ep=num_training_steps_per_epoch,
            cooldown_epochs=cooldown.epochs,
            cooldown_steps=cooldown.steps,
        )
    else:
        raise NotImplementedError(f"Scheduler {scheduler} not implemented.")

    if not schedule_weight_decay:
        # Keep weight decay constant if schedule_weight_decay is False
        wd_schedule_values = weight_decay * np.ones_like(wd_schedule_values)
    elif power_lines_wd_scaling:
        assert num_tokens is not None and model_size is not None
        wd_schedule_values = power_lines_wd_scheduler(
            name="wd_schedule",
            batch_size=total_batch_size,
            base_lr=lr,
            epochs=main_schedule_epochs,
            niter_per_ep=num_training_steps_per_epoch,
            num_tokens=num_tokens,
            model_size=model_size,
            max_wd=max_wd,
            c_tau=c_tau,
            m_tau=m_tau,
            init_data_seen=init_data_seen,
            cooldown_wd=cooldown_wd,
            wd_cooldown_type=wd_cooldown_type,
            cooldown_epochs=cooldown.epochs,
            cooldown_steps=cooldown.steps,
        )

    lr_schedule_values = np.concatenate((frozen_lr_schedule_values, main_lr_schedule_values))
    wd_schedule_values = np.concatenate((frozen_wd_schedule_values, wd_schedule_values))
    logger.info("Max WD = %.7f, Min WD = %.7f" % (max(wd_schedule_values), min(wd_schedule_values)))

    return lr_schedule_values, wd_schedule_values


def constant_scheduler(base_value, epochs, niter_per_ep):
    return base_value * np.ones(epochs * niter_per_ep)


def cosine_scheduler(
    name: str,
    base_value: float,
    final_value: float,
    epochs: int,
    niter_per_ep: int,
    warmup_epochs: int = 0,
    start_warmup_value: float = 0,
    warmup_steps: Optional[int] = None,
):
    """Cosine scheduler with optional warmup.

    Args:
        name: Scheduler name.
        base_value: Value at the beginning of the cosine schedule.
        final_value: Value at the end of the cosine schedule.
        epochs: Number of total training epochs.
        niter_per_ep: Number of iterations per epoch.
        warmup_epochs: Number of warmup epochs. Defaults to 0.
        start_warmup_value: Value at the start of the warmup. Defaults to 0.
        warmup_steps: Number of warmup steps. If set, warmup_epochs will be ignored.
            Defaults to None.

    Returns:
        np.ndarray: Schedule values.
    """
    warmup_schedule = np.array([])
    total_iters = epochs * niter_per_ep

    if warmup_steps:
        warmup_iters = warmup_steps
        if warmup_iters > total_iters:
            warmup_iters = 0
            logger.warning(
                f"Warmup iterations {warmup_iters} exceed total iterations {total_iters}."
                "Turning off warmup."
            )
    else:
        if warmup_epochs > epochs:
            warmup_iters = 0
            logger.warning(
                f"Warmup epochs {warmup_epochs} exceed total epochs {epochs}. "
                "Turning off warmup."
            )
        else:
            warmup_iters = warmup_epochs * niter_per_ep

    logger.info(f"Set warmup steps for {name} = {warmup_iters}")

    if warmup_iters > 0:
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)
    else:
        warmup_schedule = None

    iters = np.arange(epochs * niter_per_ep - warmup_iters)
    n = len(iters)
    schedule = final_value + 0.5 * (base_value - final_value) * (1.0 + np.cos(np.pi * iters / n))

    if warmup_schedule is not None:
        schedule = np.concatenate((warmup_schedule, schedule))

    assert (
        len(schedule) == total_iters
    ), f"len(schedule) = {len(schedule):_}, total_iters = epochs * niter_per_ep = {total_iters:_}"
    return schedule


def inverse_sqrt_scheduler(
    base_value: float,
    final_value: float,
    epochs: int,
    niter_per_ep: int,
    warmup_epochs: int = 0,
    start_warmup_value: int = 0,
    warmup_steps: Optional[int] = None,
    cooldown_epochs: int = 0,
    cooldown_steps: Optional[int] = None,
    timescale: int = 10_000,
):

    warmup_iters = warmup_epochs * niter_per_ep
    if warmup_steps:
        warmup_iters = warmup_steps

    cooldown_iters = cooldown_epochs * niter_per_ep
    if cooldown_steps:
        cooldown_iters = cooldown_steps

    logger.info("Set warmup steps = %d" % warmup_iters)
    logger.info("Set cooldown steps = %d" % cooldown_iters)

    # Warmup schedule
    if warmup_epochs or warmup_steps:
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)
    else:
        warmup_schedule = np.array([])

    # Inverse square-root LR schedule
    iters = np.arange(epochs * niter_per_ep - warmup_iters - cooldown_iters)
    if base_value == final_value:
        schedule = base_value * np.ones(len(iters))
    else:
        schedule = base_value / np.sqrt((iters + timescale) / timescale)

    # Cooldown schedule
    if cooldown_epochs or cooldown_steps:
        cooldown_schedule = np.linspace(schedule[-1], final_value, cooldown_iters)
    else:
        cooldown_schedule = np.array([])

    schedule = np.concatenate((warmup_schedule, schedule, cooldown_schedule))

    assert len(schedule) == epochs * niter_per_ep
    return schedule


def wsd_one_minus_sqrt_scheduler(
    name: str,
    base_value: float,
    epochs: int,
    niter_per_ep: int,
    warmup_epochs: int = 0,
    start_warmup_value: float = 0,
    warmup_steps: Optional[int] = None,
    cooldown_epochs: int = 0,
    cooldown_steps: Optional[int] = None,
) -> np.ndarray:
    """WSD scheduler with 1-sqrt decay as per https://arxiv.org/pdf/2405.18392

    Args:
        name: Scheduler name.
        base_value: Constant lr value (after warmup).
        epochs: Number of total training epochs.
        niter_per_ep: Number of iterations per epoch.
        warmup_epochs: Number of warmup epochs. Defaults to 0.
        start_warmup_value: Value at the start of the warmup. Defaults to 0.
        warmup_steps: Number of warmup steps. If set, warmup_epochs will be ignored.
            Defaults to None.
        cooldown_epochs: Number of cooldown epochs. Defaults to 0.
        cooldown_steps: Number of cooldown steps. If set, cooldown_epochs will be ignored.
            Defaults to None.

    Returns:
        np.ndarray: Schedule values.
    """

    total_iters = epochs * niter_per_ep

    warmup_iters = warmup_epochs * niter_per_ep
    if warmup_steps:
        warmup_iters = warmup_steps

    cooldown_iters = cooldown_epochs * niter_per_ep
    if cooldown_steps:
        cooldown_iters = cooldown_steps

    assert (
        warmup_iters + cooldown_iters < total_iters
    ), "Warmup + cooldown must be less than total iters"
    logger.info(f"Set warmup steps for {name} = {warmup_iters}")
    logger.info(f"Set cooldown steps for {name} = {cooldown_iters}")

    # Warmup schedule
    if warmup_epochs or warmup_steps:
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)
    else:
        warmup_schedule = np.array([])

    # Static schedule
    static_iters = total_iters - warmup_iters - cooldown_iters
    static_schedule = base_value * np.ones(static_iters)

    # Cooldown schedule
    if cooldown_epochs or cooldown_steps:
        cooldown_schedule = (
            1 - np.sqrt(np.arange(1, cooldown_iters + 1) / cooldown_iters)
        ) * base_value
    else:
        cooldown_schedule = np.array([])

    schedule = np.concatenate((warmup_schedule, static_schedule, cooldown_schedule))

    assert len(schedule) == epochs * niter_per_ep
    return schedule


def power_lines_wd_scheduler(
    name,
    batch_size,
    base_lr,
    epochs,
    niter_per_ep,
    num_tokens,
    model_size,
    max_wd,
    c_tau,
    m_tau,
    init_data_seen,  # account for resuming e.g for fine-tuning
    cooldown_wd,
    wd_cooldown_type,
    cooldown_epochs,
    cooldown_steps,
) -> np.ndarray:

    logger.info(f"Power lines c_tau: {c_tau}")
    logger.info(f"Power lines m_tau: {m_tau}")

    total_iters = epochs * niter_per_ep

    if cooldown_wd:
        cooldown_iters = cooldown_epochs * niter_per_ep
        if cooldown_steps:
            cooldown_iters = cooldown_steps
    else:
        cooldown_iters = 0

    assert cooldown_iters < total_iters, "Cooldown must be less than total iters"
    logger.info(f"Set cooldown steps for {name} = {cooldown_iters}")

    toks_per_step = num_tokens / total_iters
    toks_seen = np.arange(1, total_iters + 1) * toks_per_step + init_data_seen

    wd_schedule = batch_size * ((toks_seen / model_size) ** -m_tau) / (c_tau * base_lr * toks_seen)

    # Clip peak weight decay to max_wd
    wd_schedule = np.minimum(wd_schedule, max_wd)

    # Overwrite cooldown portion with linear decay to zero
    if cooldown_wd and (cooldown_epochs or cooldown_steps):
        if wd_cooldown_type == "linear":
            cooldown_schedule = np.linspace(wd_schedule[-cooldown_iters], 0, cooldown_iters)
        elif wd_cooldown_type == "inv_sqrt":
            cooldown_schedule = (
                1 - np.sqrt(np.arange(1, cooldown_iters + 1) / cooldown_iters)
            ) * wd_schedule[-cooldown_iters]
        else:
            logger.info(
                f"wd_cooldown_type {wd_cooldown_type} not recognized, not applying cooldown."
            )
            cooldown_schedule = wd_schedule[-cooldown_iters:]
        wd_schedule[-cooldown_iters:] = cooldown_schedule

    assert len(wd_schedule) == epochs * niter_per_ep

    return wd_schedule
