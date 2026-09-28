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
import json
from typing import Callable, Dict, List, Optional, Set

from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig

from omnidimm.model.fm import FourM
from omnidimm.utils.distributed import is_main_process


def get_fm_optimizer(
    base_lr: float,
    frozen_model_base_lr: Optional[float],
    weight_decay: float,
    total_batch_size: int,
    accum_iter: int,
    filter_bias_and_bn: bool,
    skip_list: Optional[List[str]],
    get_num_layer: Optional[Callable],
    get_layer_scale: Optional[Callable],
    decoder_decay: Optional[float],
    no_lr_scale_list: List,
    model: FourM,
    algorithm: DictConfig,
):

    # From the power lines paper (https://arxiv.org/abs/2505.13738)
    # we can instead keep lr fixed and scale weight decay w.r.t data and batch size
    lr = base_lr

    if frozen_model_base_lr:
        frozen_model_base_lr = frozen_model_base_lr
    else:
        frozen_model_base_lr = lr

    if is_main_process():
        logger.info("LR = %.8f" % lr)
        logger.info("Total (effective) batch size = %d" % total_batch_size)
        logger.info("Accumulate grad iterations = %d" % accum_iter)

    # Basic weight decay scaling, which can be overridden by the scheduler
    # if we want to use e.g. power lines scaling instead
    weight_decay = weight_decay / model.dataset_multiplier * total_batch_size

    # If using muP, weight decay should be scaled by the width_multiplier
    if model.mup_settings is not None and model.mup_settings.get("use_mup", False):
        width_multiplier = model.mup_settings.width_multiplier
        weight_decay = width_multiplier * weight_decay

    logger.info(f"Using weight decay = {weight_decay} after scaling")

    if weight_decay or (
        model.mup_settings is not None
        and model.mup_settings.get("use_mup", False)
        and model.mup_settings.get("hidden_lr_scaling", False)
    ):
        skip = {}
        if skip_list is not None:
            skip = skip_list
        elif hasattr(model, "no_weight_decay"):
            skip = model.no_weight_decay()
        decoder = {}
        if hasattr(model, "decoder_weight_decay"):
            decoder = model.decoder_weight_decay()  # type: ignore
        params = get_parameter_groups(
            model=model,
            weight_decay=weight_decay,
            skip_list=skip,
            get_num_layer=get_num_layer,
            get_layer_scale=get_layer_scale,
            decoder_decay=decoder_decay,
            decoder_list=decoder,
            no_lr_scale_list=no_lr_scale_list,
            filter_bias_and_bn=filter_bias_and_bn,
            mup_settings=model.mup_settings,
        )
        weight_decay = 0.0
    else:
        params = model.parameters()

    optimizer_partial = instantiate(algorithm)
    optimizer = optimizer_partial(
        params=params,
        lr=lr,
        weight_decay=weight_decay,
    )

    return optimizer


def get_parameter_groups(
    model,
    weight_decay=1e-5,
    skip_list=(),
    get_num_layer=None,
    get_layer_scale=None,
    decoder_decay=None,
    decoder_list=(),
    no_lr_scale_list=[],
    filter_bias_and_bn=True,
    mup_settings: Optional[DictConfig] = None,
):
    parameter_group_names = {}
    parameter_group_vars = {}

    for name, param in model.named_parameters():
        # Remove wrapped module to be compatible with FSDP
        name = name.replace("_fsdp_wrapped_module.", "")

        if not param.requires_grad:
            continue  # frozen weights

        # Assign weight decay values
        # Previously, this checked if (param.shape) == 1 which is incompatible with FSDP, which flattens all params

        # norm and bias terms will be excluded from weight decay
        if filter_bias_and_bn and ("norm." in name or ".norm" in name or name.endswith(".bias")):
            group_name = "no_decay"
            this_weight_decay = 0.0
        # Custom skip list
        elif name.endswith(".lookup_table_weight") or name.endswith(".gamma") or name in skip_list:
            group_name = "no_decay"
            this_weight_decay = 0.0
        # The model can be a wrapper to the encoder and the decoder
        elif decoder_decay is not None and (
            "decoder" in name.split(".")[:2] or name in decoder_list
        ):
            group_name = "decoder_decay"
            this_weight_decay = decoder_decay
        else:
            group_name = "decay"
            this_weight_decay = weight_decay

        # If using muP, hidden param lr should be scaled by the width_multiplier
        if (
            mup_settings is not None
            and mup_settings.get("use_mup", False)
            and (
                name.endswith("qkv.weight")
                or name.endswith("q.weight")
                or name.endswith("kv.weight")
                or name.endswith("fc1.weight")
                or name.endswith("fc3.weight")
                or name.endswith("fc2.weight")
                or name.endswith("proj.weight")
                or name.endswith("decoder_proj_context.weight")
            )
        ):
            group_name = "mup_" + group_name

        # Assign layer ID for LR scaling
        skip_scale = False
        if get_num_layer is not None:
            layer_id = get_num_layer(name)
            group_name = "layer_%d_%s" % (layer_id, group_name)
            if name in no_lr_scale_list:
                skip_scale = True
                group_name = f"{group_name}_no_lr_scale"
        else:
            layer_id = None

        if group_name not in parameter_group_names:
            if get_layer_scale is not None and not skip_scale:
                scale = get_layer_scale(layer_id)
            elif (
                mup_settings is not None
                and mup_settings.get("use_mup", False)
                and mup_settings.get("hidden_lr_scaling", False)
                and not skip_scale
                and "mup" in group_name
            ):
                # Scale learning rate inverse to the width multiplier for muP
                scale = 1 / mup_settings.width_multiplier
            else:
                scale = 1.0

            parameter_group_names[group_name] = {
                "weight_decay": this_weight_decay,
                "params": [],
                "lr_scale": scale,
            }
            parameter_group_vars[group_name] = {
                "weight_decay": this_weight_decay,
                "params": [],
                "lr_scale": scale,
            }

        parameter_group_vars[group_name]["params"].append(param)
        parameter_group_names[group_name]["params"].append(name)

    # Print parameter groups with various levels of detail depending on verbosity level
    if is_main_process():
        # Instead of printing the full parameter group names, print a simplified version
        # that only includes the shortest prefix that distinguishes the groups
        simplified_parameter_group_names = get_simplified_params_dict(parameter_group_names)
        logger.trace(f"Param groups = {json.dumps(simplified_parameter_group_names, indent=2)}")
    return list(parameter_group_vars.values())


def get_simplified_params_dict(params_dict):
    simplified_params_dict = {}
    params = {}
    # Copy everything except the "params" key
    for k in params_dict.keys():
        simplified_params_dict[k] = {
            inner_k: inner_v for inner_k, inner_v in params_dict[k].items() if inner_k != "params"
        }
        if "params" in params_dict[k]:
            params[k] = params_dict[k]["params"]
    if params:
        # Simplify the params key by only including the shortest prefix that
        # distinguishes the groups
        repeated_prefixes = set()
        are_prefixes_unique = False
        prefix_sets = {}

        while not are_prefixes_unique:
            prefix_sets = {
                k: get_shortest_prefixes(names=v, repeated_prefixes=repeated_prefixes)
                for k, v in params.items()
            }
            are_prefixes_unique, common_prefixes = check_unique_sets(prefix_sets)
            repeated_prefixes.update(common_prefixes)

        for k, v in prefix_sets.items():
            simplified_params_dict[k]["params"] = list(v)
    return simplified_params_dict


def get_shortest_prefixes(names: List[str], repeated_prefixes: Set[str]):
    prefixes = set()
    for name in names:
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            prefix = ".".join(parts[:i])
            if i < len(parts):
                # Add asterisk to indicate that there are nested parameters
                prefix += ".*"
            if prefix not in repeated_prefixes:
                if prefix not in prefixes:
                    prefixes.add(prefix)
                break
    return prefixes


def check_unique_sets(dict_of_sets: Dict[str, Set[str]]):
    keys = list(dict_of_sets.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            set1 = dict_of_sets[keys[i]]
            set2 = dict_of_sets[keys[j]]
            if not set1.isdisjoint(set2):
                return False, set1.intersection(set2)
    return True, set()
