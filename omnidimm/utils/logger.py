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
import time
from collections import defaultdict, deque

import psutil
import torch
import torch.distributed as dist
import wandb
from hydra.core.hydra_config import HydraConfig
from loguru import logger
from omegaconf import OmegaConf
from wandb.errors import CommError

from .distributed import is_dist_avail_and_initialized, is_main_process


class SmoothedValue(object):
    """Track a series of values and provide access to smoothed values over a
    window or the global series average.
    """

    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{median:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self):
        """
        Warning: does not synchronize the deque!
        """
        if not is_dist_avail_and_initialized():
            return
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device="cuda")
        dist.barrier()
        dist.all_reduce(t)
        t = t.tolist()
        self.count = int(t[0])
        self.total = t[1]

    @property
    def median(self):
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        if self.count == 0:
            return 0.0
        return self.total / self.count

    @property
    def max(self):
        if self.count == 0:
            return 0.0
        return max(self.deque)

    @property
    def value(self):
        if self.count == 0:
            return 0.0
        return self.deque[-1]

    def __str__(self):
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg,
            max=self.max,
            value=self.value,
        )

    def reset(self):
        self.deque.clear()
        self.total = 0.0
        self.count = 0


class MetricLogger(object):
    def __init__(self, delimiter="\t"):
        self.meters = defaultdict(SmoothedValue)
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr):
        if attr in self.meters:
            return self.meters[attr]
        if attr in self.__dict__:
            return self.__dict__[attr]
        raise AttributeError("'{}' object has no attribute '{}'".format(type(self).__name__, attr))

    def __str__(self):
        loss_str = []
        for name, meter in self.meters.items():
            loss_str.append("{}: {}".format(name, str(meter)))
        return self.delimiter.join(loss_str)

    def synchronize_between_processes(self):
        for meter in self.meters.values():
            meter.synchronize_between_processes()

    def add_meter(self, name, meter):
        self.meters[name] = meter

    def log_every(self, iterable, print_freq, iter_len=None, header=None):
        iter_len = iter_len if iter_len is not None else len(iterable)
        i = 0
        if not header:
            header = ""
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt="{avg:.4f}")
        data_time = SmoothedValue(fmt="{avg:.4f}")
        space_fmt = ":" + str(len(str(iter_len))) + "d"
        log_msg = [
            header,
            "[{0" + space_fmt + "}/{1}]",
            "eta: {eta}",
            "{meters}",
            "time: {time}",
            "data: {data}",
        ]
        if torch.cuda.is_available():
            log_msg.append("max GPU mem: {gpu_memory:.0f}")
            log_msg.append("max CPU mem: {cpu_memory:.0f}")
        log_msg = self.delimiter.join(log_msg)
        GB = 1024.0 * 1024.0 * 1024.0
        for obj in iterable:
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0 or i == iter_len - 1:
                if iter_len > 0:
                    eta_seconds = iter_time.global_avg * (iter_len - i)
                    eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
                else:
                    eta_string = "?"
                if torch.cuda.is_available() and is_main_process():
                    logger.info(
                        log_msg.format(
                            i,
                            iter_len if iter_len > 0 else "?",
                            eta=eta_string,
                            meters=str(self),
                            time=str(iter_time),
                            data=str(data_time),
                            gpu_memory=torch.cuda.max_memory_allocated() / GB,
                            cpu_memory=psutil.virtual_memory().used / GB,
                        )
                    )
                elif is_main_process():
                    logger.info(
                        log_msg.format(
                            i,
                            iter_len if iter_len > 0 else "?",
                            eta=eta_string,
                            meters=str(self),
                            time=str(iter_time),
                            data=str(data_time),
                        )
                    )
            i += 1
            end = time.time()
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        time_per_iter_str = "{:.4f}".format(total_time / iter_len) if iter_len > 0 else "?"

        if is_main_process():
            logger.success(
                "{} Total time: {} ({} s / it)".format(header, total_time_str, time_per_iter_str)
            )


class WandbLogger(object):
    def __init__(self, cfg):
        assert is_main_process(), "WandbLogger should be initialized only on main process"

        wandb.config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
        self.step = None
        name = getattr(cfg, "wandb_run_name", None)
        entity = getattr(cfg, "wandb_entity", None)

        # Throws some errors with optuna, so this is to be safe
        try:
            id_ = "+".join(HydraConfig.get().overrides.task)
        except:
            id_ = str(hash("+".join(cfg)))

        id_ = str(hash("+".join(cfg)))

        if name is None:  # Could also have a name that is none
            name = id_

        self._enabled = True
        try:
            wandb.init(
                config=wandb.config,  # type: ignore
                project=cfg.experiment,
                entity=entity,
                name=name,
                settings=wandb.Settings(init_timeout=120),
                id=str(hash("+".join(HydraConfig.get().overrides.task))),
                resume="allow",
            )
        except CommError as e:
            logger.error(f"wandb init failed with CommError: {e}. Retrying in offline mode...")
            try:
                wandb.init(
                    config=wandb.config,  # type: ignore
                    project=cfg.experiment,
                    entity=entity,
                    name=name,
                    settings=wandb.Settings(mode="offline", init_timeout=120),
                    # Do not try to resume or reuse previous id in offline mode
                    id=None,
                    resume=None,
                )
            except Exception as e2:
                logger.error(f"wandb init failed again with Exception: {e2}. Giving up...")
                self._enabled = False
        except Exception as e:
            logger.error(f"wandb init failed with Exception: {e}. Giving up...")
            self._enabled = False

    def wandb_safe_log(self, *args, **kwargs):
        if not self._enabled:
            return
        try:
            wandb.log(*args, **kwargs)
        except (CommError, BrokenPipeError):
            logger.warning("wandb logging failed, skipping...")

    def log(self, *args, **kwargs):
        # Alias for wandb_safe_log to maintain compatibility with wandb
        self.wandb_safe_log(*args, **kwargs)

    def set_step(self, step=None):
        if step is not None:
            self.step = step
        else:
            if self.step is None:
                self.step = 0
            else:
                self.step += 1

    def update(self, metrics):
        log_dict = dict()
        for k, v in metrics.items():
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                v = v.item()
            log_dict[k] = v

        self.wandb_safe_log(log_dict, step=self.step)

    def flush(self):
        pass

    def finish(self):
        if not self._enabled:
            return
        try:
            wandb.finish()
        except (CommError, BrokenPipeError):
            if is_main_process():
                logger.warning("wandb failed to finish")
