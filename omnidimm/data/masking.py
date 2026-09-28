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
Compute masks for tokens in encoder and decoder for all the modalities.

Code adapted from https://github.com/apple/ml-4m/blob/main/fourm/data/masking.py
"""

import itertools
import random
import re
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import torch
from einops import rearrange, repeat
from loguru import logger
from omegaconf import DictConfig
from torch.distributions import Dirichlet

from omnidimm.tokenizers.text.utils import FourMTextTokenizer
from omnidimm.utils.misc import to_2tuple

from .transforms import get_transform_key


class UnifiedMasking(object):
    # Modalities in which input_budget + target_budget should not exceed the number of tokens
    mod_reduce = ["multi_img", "non_seq", "multi_non_seq", "multi_img"]

    def __init__(
        self,
        modalities: List[str],
        modality_info: DictConfig,
        input_tokens_range: Optional[List[int]],
        target_tokens_range: Optional[List[int]],
        max_tries: int,
        eps: float,
        keep_prob_decay_factor: float,
        text_tokenizer: Optional[FourMTextTokenizer] = None,
        sampling_weights: Optional[List[float]] = None,
        mv_ordering_type: Literal[
            "per_modality_random", "shared_random", "fixed", "shared_plucker_fps"
        ] = "per_modality_random",
        max_possible_mv_views: Optional[int] = None,
        min_tokens_per_sample: Optional[dict] = None,
        num_view_sampling_strategy: Literal["uniform", "geometric"] = "uniform",
        view_sampling_geometric_p: float = 0.5,
        subset_modalities_missing: Optional[str] = None,
    ):
        """Performs masking on a dict of modalities (both image based and sequence based modalities)

        Args:
            modalities: List with the names of all the modalities used (either as input or output)
            modality_info: DictConfig with the modalities and their corresponding information
            input_tokens_range: Range of number of tokens to mask in the input
            target_tokens_range: Range of number of tokens to mask in the target
            max_tries: Maximum number of tries to find a valid token budgets
            eps: Minimum value of Dirichlet concentrations
            keep_prob_decay_factor: Decay factor for the keep probability
            text_tokenizer: Tokenizer to use for text modalities
            sampling_weights: Sampling weights for the mixture of Dirichlet distributions
            num_view_sampling_strategy: Strategy for sampling the number of views
            view_sampling_geometric_p: Parameter for geometric view sampling
        """
        # The input and target tokens range is a list of [min_tokens, num_tokens]
        # Replace min_tokens by num_tokens if the former is not specified
        if input_tokens_range is not None:
            if input_tokens_range[0] is None:
                input_tokens_range[0] = input_tokens_range[1]
            self.input_tokens_range = to_2tuple(input_tokens_range)
        else:
            logger.warning(
                "Input tokens range not specified. Setting the range to the maximum number of "
                "tokens so that no input tokens will be masked. "
                "This is fine for downstream task transfers but NOT intended for the pre-training."
            )
            self.input_tokens_range = None

        if target_tokens_range is not None:
            if target_tokens_range[0] is None:
                target_tokens_range[0] = target_tokens_range[1]
            self.target_tokens_range = to_2tuple(target_tokens_range)
        else:
            self.target_tokens_range = None

        # Only get modality info of the modalities used for a given experiment
        self.modality_info = {k: val for k, val in modality_info.items() if k in modalities}
        self.num_modalities = len(self.modality_info)

        max_tokens = sum(self.modality_info[mod].get("max_tokens", 0) for mod in modalities)

        if (self.input_tokens_range is not None) and (max_tokens <= self.input_tokens_range[0]):
            logger.critical(
                f"Input tokens range lower bound ({self.input_tokens_range[0]}) should be less than"
                f" the sum of max tokens across modalities ({max_tokens}). "
                "Otherwise, no gradients will be computed as there won't be targets. "
                'This will likely produce an error "element X of tensors does not require grad '
                'and does not have a grad_fn". '
                "Select num_input_token and num_target_token values in 4m_config.yaml "
                "according to your modalities' token counts."
            )

        self.max_tries = max_tries

        self.min_tokens = torch.tensor([mod["min_tokens"] for mod in self.modality_info.values()])

        self.max_tokens = None
        self.num_views = {}

        self.num_view_sampling_strategy = num_view_sampling_strategy
        self.view_sampling_geometric_p = view_sampling_geometric_p

        self.mv_ordering_type = mv_ordering_type
        self.mv_modalities = [k for k, v in self.modality_info.items() if "multi" in v["type"]]

        self.unposed_mv_modalities = [
            k for k, v in self.modality_info.items() if v.get("unposed_multiview", False)
        ]

        if self.mv_ordering_type == "shared_random_plucker_fps" and len(self.mv_modalities) > 0:
            logger.warning(
                "There are unposed multiview modalities present while using shared random plucker "
                "for randomness. However, the unposed modalities do not have plucker rays assigned "
                "so for {self.unposed_mv_modalities} the view ordering will be per-modality random."
            )

        if max_possible_mv_views is not None:
            self.max_unposed_views = max_possible_mv_views
        elif self.unposed_mv_modalities:
            self.max_unposed_views = max([
                self.modality_info[mod]["max_views"]
                for mod in self.unposed_mv_modalities
                if "max_views" in self.modality_info[mod]
            ])
        else:
            self.max_unposed_views = 0

        # If we want to do something like finetuning, want to be able to force a modality
        # to be sampled all the time, while potentially maintaining other modalities sampling

        # This dict defines this minimum as has the shape:

        if min_tokens_per_sample is not None:
            self.min_tokens_per_sample = {}
            self.min_tokens_per_sample["input"] = torch.tensor([
                min_tokens_per_sample["input"][k] if k in min_tokens_per_sample["input"] else 0
                for k in self.modality_info.keys()
            ])
            self.min_tokens_per_sample["target"] = torch.tensor([
                min_tokens_per_sample["target"][k] if k in min_tokens_per_sample["target"] else 0
                for k in self.modality_info.keys()
            ])
        else:
            self.min_tokens_per_sample = {
                io: torch.zeros(self.num_modalities, dtype=torch.int) for io in ["input", "target"]
            }

        self.reduce_mod = torch.tensor(
            [mod["type"] in self.mod_reduce for mod in self.modality_info.values()]
        )

        self.subset_modalities_missing = subset_modalities_missing
        # Dirichlet sampling (supports a mixture of multiple Dirichlet distributions)
        input_alphas = torch.tensor([mod["input_alphas"] for mod in self.modality_info.values()])
        input_alphas = rearrange(input_alphas, "nmod nmix -> nmix nmod")
        self.input_dirichlets = [
            Dirichlet(torch.clamp(input_alpha, min=eps)) for input_alpha in input_alphas
        ]
        target_alphas = torch.tensor([mod["target_alphas"] for mod in self.modality_info.values()])
        target_alphas = rearrange(target_alphas, "nmod nmix -> nmix nmod")
        self.target_dirichlets = [
            Dirichlet(torch.clamp(target_alpha, min=eps)) for target_alpha in target_alphas
        ]
        assert len(self.input_dirichlets) == len(
            self.target_dirichlets
        ), "Input and target dirichlets should have the same length"

        self.num_dirichlets = len(self.input_dirichlets)
        self.dirichlet_dict = None
        if self.subset_modalities_missing is not None and len(self.subset_modalities_missing) > 0:
            # Drop entries that don't refer to a modality actually used in this experiment
            # (e.g. when the config inherits a `subset_modalities_missing` list from a
            # different checkpoint). Silently asserting was a footgun every time someone
            # composed `generation.yaml` against a smaller in/out_domains list.
            valid = [m for m in self.subset_modalities_missing if m in self.modality_info]
            ignored = [m for m in self.subset_modalities_missing if m not in self.modality_info]
            if ignored:
                logger.warning(
                    "Dropping {} from `subset_modalities_missing` — not present in the active "
                    "`modality_info` (active modalities: {}).",
                    ignored,
                    sorted(self.modality_info.keys()),
                )
            self.subset_modalities_missing = valid
            if valid:
                self.dirichlet_dict = self.build_dirichlet_dict(eps)

        if sampling_weights is not None:
            assert (
                len(sampling_weights) == self.num_dirichlets
            ), "Sampling weights should match the number of Dirichlets"
            self.sampling_weights = torch.tensor(sampling_weights)
        else:
            self.sampling_weights = None

        self.keep_prob_decay_factor = keep_prob_decay_factor

        self.setup_text_tokenizer(text_tokenizer)

    def build_dirichlet_dict(self, eps=1e-6):
        modality_names = list(self.modality_info.keys())

        input_alphas = torch.tensor([mod["input_alphas"] for mod in self.modality_info.values()])
        input_alphas = rearrange(input_alphas, "nmod nmix -> nmix nmod")

        target_alphas = torch.tensor([mod["target_alphas"] for mod in self.modality_info.values()])

        target_alphas = rearrange(target_alphas, "nmod nmix -> nmix nmod")

        # Map modality -> index
        self.mod2idx = {m: i for i, m in enumerate(modality_names)}

        # All subsets of possibly missing modalities
        all_missing_subsets = []
        for r in range(len(self.subset_modalities_missing) + 1):
            all_missing_subsets.extend(itertools.combinations(self.subset_modalities_missing, r))

        dirichlet_dict = {}

        for missing_subset in all_missing_subsets:
            missing_subset = tuple(sorted(missing_subset))  # key

            # indices of modalities that are PRESENT
            present_indices = [self.mod2idx[m] for m in modality_names if m not in missing_subset]

            # slice alphas
            input_sub = input_alphas[:, present_indices]
            target_sub = target_alphas[:, present_indices]

            # build Dirichlets per mixture component
            input_dirs = [Dirichlet(torch.clamp(alpha, min=eps)) for alpha in input_sub]
            target_dirs = [Dirichlet(torch.clamp(alpha, min=eps)) for alpha in target_sub]

            reduce_mod = torch.tensor([
                self.modality_info[mod]["type"] in self.mod_reduce
                for mod in self.modality_info
                if mod not in missing_subset
            ])

            min_tokens_per_sample = {}
            min_tokens_per_sample["input"] = self.min_tokens_per_sample["input"][present_indices]
            min_tokens_per_sample["target"] = self.min_tokens_per_sample["target"][present_indices]

            dirichlet_dict[missing_subset] = {
                "input": input_dirs,
                "target": target_dirs,
                "present_modalities": [modality_names[i] for i in present_indices],
                "reduce_mod": reduce_mod,
                "min_tokens_per_sample": min_tokens_per_sample,
                "min_tokens": self.min_tokens[present_indices],
            }

        return dirichlet_dict

    def setup_text_tokenizer(
        self,
        text_tokenizer: Optional[FourMTextTokenizer] = None,
    ):
        if text_tokenizer is not None:
            self.text_tokenizer = text_tokenizer

            self.sentinel_to_id = text_tokenizer.sentinel_to_id
            self.sentinel_ids = text_tokenizer.sentinel_ids
            self.pad_id = text_tokenizer.pad_id
            self.eos_id = text_tokenizer.eos_id

            real_vocab_size = self.text_tokenizer.get_vocab_size()

            for mod_name, mod in self.modality_info.items():
                # Check vocabulary size is correct for all text-based modalities
                if mod["type"] == "seq_text":
                    config_vocab_size = mod["encoder_embedding"].vocab_size
                    assert real_vocab_size == config_vocab_size, (
                        f"Vocabulary size mismatch between configuration ({config_vocab_size}) "
                        f"for modality {mod_name} and text tokenizer ({real_vocab_size}). "
                        "Please update the configuration."
                    )

    def input_token_budget(self, num_input_tokens, dir_idx=0, dirichlet_dict_key=None):
        """Sample a token budget for the input

        Args:
            num_input_tokens: Number of tokens in the input
            dir_idx: Index of the list of Dirichlet concentration parameters to use

        Returns:
            Token budget for the input
        """
        # Get the number of tokens for each modality

        # We want at least 95% of the set tokens used
        min_accepted_tokens = np.floor(0.95 * num_input_tokens).astype(int)
        if dirichlet_dict_key is not None:
            sample_input_dirichlets = self.dirichlet_dict[dirichlet_dict_key]["input"]
            min_tokens = self.dirichlet_dict[dirichlet_dict_key]["min_tokens"]
        else:
            sample_input_dirichlets = self.input_dirichlets
            min_tokens = self.min_tokens

        input_token_budget = None
        for _ in range(self.max_tries):
            input_token_budget = (
                (sample_input_dirichlets[dir_idx].sample() * num_input_tokens).floor().int()
            )
            # Adding an extra clip here helps maintain the sampled tokens close to the budget
            input_token_budget = torch.clamp(input_token_budget, max=self.max_tokens)

            # ``torch.Size`` expects Python integers. A zero-dimensional tensor happened to be
            # accepted by older PyTorch versions, but the current RCP torch raises on the dummy
            # subset samples where this redistribution path is exercised.
            diff = int(num_input_tokens - input_token_budget.sum().item())
            # Adds the remaining tokens by sampling from the Dirichlet and taking the argmax
            # This avoids adding tokens to modalities that shouldn't be sampled
            # (i.e. with alphas ~=0)
            input_token_budget += torch.bincount(
                sample_input_dirichlets[dir_idx].sample(torch.Size((diff,))).argmax(dim=-1),
                minlength=len(input_token_budget),
            )

            # If token budget is over max tokens for a given modality, set it to max
            input_token_budget = torch.clamp(input_token_budget, max=self.max_tokens)

            # Note that this implementation means that you might get less than the input
            # token budget (if some modalities are clamped), but never more.
            if (
                input_token_budget >= min_tokens
            ).all() and input_token_budget.sum() >= min_accepted_tokens:
                return input_token_budget.tolist()

        logger.debug("More than max tries for input!")
        assert input_token_budget is not None
        return input_token_budget.tolist()

    def compute_max_tokens(self, mod_dict=None, dirichlet_dict_key=None):
        max_tokens = []
        for mod_name, mod in self.modality_info.items():
            # Missing modalities are excluded from the token budget, but multiview entries still
            # need a sampled view count so that the later masking pass can construct a valid
            # zero-budget placeholder instead of looking up a missing view permutation.
            is_missing = dirichlet_dict_key is not None and mod_name in dirichlet_dict_key
            if "multi" in mod["type"]:
                # Randomly choose number of views for multi-input modality
                assert "min_views" in mod and "max_views" in mod, (
                    "min_views and max_views need to be specified in 4m_config.yaml "
                    "for multi-input modality"
                )

                # We may want to bias training to seeing more or less views on average
                if self.num_view_sampling_strategy == "uniform":
                    num_views = random.randint(mod["min_views"], mod["max_views"])
                elif self.num_view_sampling_strategy == "geometric":
                    # Sample number of views from a geometric distribution and clip to the max
                    num_views = np.random.geometric(p=self.view_sampling_geometric_p)
                    # This naive clipping biases to seeing the min and max more, which is fine
                    num_views = np.clip(num_views, mod["min_views"], mod["max_views"])
                elif self.num_view_sampling_strategy == "uniform_with_sv_mix":
                    # Uniform sampling of [2,N] views with probability p, otherwise 1 view
                    if random.random() < self.view_sampling_geometric_p:
                        num_views = 1
                    else:
                        num_views = random.randint(2, mod["max_views"])
                else:
                    raise ValueError(
                        f"Invalid num_view_sampling_strategy: {self.num_view_sampling_strategy}"
                    )

                if mod_dict is not None:
                    mod_name_load = (
                        mod_name if mod_name in mod_dict else get_transform_key(mod_name)
                    )
                    self.num_views[mod_name] = min(num_views, mod_dict[mod_name_load].shape[0])
                else:
                    self.num_views[mod_name] = num_views
                if not is_missing:
                    max_tokens.append(mod["max_tokens"] * self.num_views[mod_name])
            else:
                if not is_missing:
                    max_tokens.append(mod["max_tokens"])
        self.max_tokens = torch.tensor(max_tokens)

    def target_token_budget(
        self, input_token_budget, num_target_tokens, dir_idx=0, dirichlet_dict_key=None
    ):
        """Sample a token budget for the target

        Args:
            input_token_budget: Token budget for the input
            num_target_tokens: Number of tokens in the target
            dir_idx: Index of the list of Dirichlet concentration parameters to use

        Returns:
            Token budget for the target
        """
        # We don't reduce the number of tokens for sequence based tasks
        assert self.max_tokens is not None

        if dirichlet_dict_key is not None:
            sample_target_dirichlets = self.dirichlet_dict[dirichlet_dict_key]["target"]
            reduce_mod = self.dirichlet_dict[dirichlet_dict_key]["reduce_mod"]
            min_tokens = self.dirichlet_dict[dirichlet_dict_key]["min_tokens"]
        else:
            sample_target_dirichlets = self.target_dirichlets
            reduce_mod = self.reduce_mod
            min_tokens = self.min_tokens

        max_tokens_remaining = torch.where(
            reduce_mod, self.max_tokens - torch.tensor(input_token_budget), self.max_tokens
        )
        max_tokens_remaining = torch.max(min_tokens, max_tokens_remaining)

        # We want at least 95% of the set tokens used
        min_accepted_tokens = np.floor(0.95 * num_target_tokens).astype(int)

        target_token_budget = None
        for i in range(self.max_tries):
            target_token_budget = (
                (sample_target_dirichlets[dir_idx].sample() * num_target_tokens).floor().int()
            )
            target_token_budget = torch.clamp(target_token_budget, max=max_tokens_remaining)
            diff = int(num_target_tokens - target_token_budget.sum().item())
            # Adds the remaining tokens by sampling from the Dirichlet and taking the argmax
            # This avoids adding tokens to modalities that shouldn't be sampled
            # (i.e. with alphas ~=0)
            target_token_budget += torch.bincount(
                sample_target_dirichlets[dir_idx].sample(torch.Size((diff,))).argmax(dim=-1),
                minlength=len(target_token_budget),
            )

            # If token budget is over max tokens for a given modality, set it to max
            target_token_budget = torch.clamp(target_token_budget, max=max_tokens_remaining)

            if (
                target_token_budget >= min_tokens
            ).all() and target_token_budget.sum() >= min_accepted_tokens:
                return target_token_budget.tolist()

        logger.debug("More than max tries for target!")
        assert target_token_budget is not None
        return target_token_budget.tolist()

    def non_seq_mask(
        self,
        tensor: torch.Tensor,
        num_tokens: int,
        input_budget: int,
        target_budget: Optional[int],
        centers: Optional[torch.Tensor] = None,
        noise_centers: float = 0.0,
    ):
        """Applies input and target masking to an input tensor not representing a sequence

        Args:
            tensor: Input tensor
            num_tokens: Number of tokens in the tensor
            input_budget: Token budget for the input
            target_budget: Token budget for the target
            centers: Tensor indicating the centers of the tokens for its posterior positional
                encoding. If not specified, use implicit values (e.g., grid for image).
            noise_centers: If > 0, sigma of zero-mean Gaussian noise added to centers to break
                exact-value correlations from precision loss in transferred data.

        Returns:
            Dictionary containing the masked image tensor, the input mask, the target mask,
                and the decoder attention mask
        """

        # Discard pad tokens (those with negative index)
        tensor = tensor.flatten()  # check that the tokens are flat early

        ids_shuffle = get_shuffled_non_pad_ids(tensor)

        input_mask = torch.ones(num_tokens, dtype=torch.bool)
        input_mask[:input_budget] = 0
        input_mask = torch.gather(input_mask, dim=0, index=ids_shuffle)

        if target_budget is None:
            # If target budget not specified, predict what is not in the input
            target_mask = ~input_mask
        else:
            # If target budget specified, select non overlapping indices to mask wrt input
            target_mask = torch.ones(num_tokens, dtype=torch.bool)
            target_mask[input_budget : input_budget + target_budget] = 0
            target_mask = torch.gather(target_mask, dim=0, index=ids_shuffle)

        decoder_attention_mask = torch.zeros(num_tokens, dtype=torch.int)
        # Add arange with small values to have different value and retrieve the lowest value
        # (in this case 0, i.e., masked) of the lowest index (the first one)
        first_mask_token = torch.argmin(
            target_mask + torch.arange(target_mask.shape[0], device=target_mask.device) * 1e-6
        )
        decoder_attention_mask[first_mask_token] = (~target_mask).sum()  # Equiv. to target budget

        return_dict = {
            "tensor": tensor,
            "input_mask": input_mask,
            "target_mask": target_mask,
            "decoder_attention_mask": decoder_attention_mask,
        }

        if centers is not None:
            if noise_centers > 0:
                centers = centers + torch.randn_like(centers) * noise_centers
            return_dict["centers"] = centers

        return return_dict

    def multi_non_seq_mask(
        self,
        tensor: torch.Tensor,
        num_tokens: int,
        num_views: int,
        max_views: int,
        input_budget: int,
        target_budget: Optional[int],
        permutation: Optional[torch.Tensor] = None,
        centers: Optional[torch.Tensor] = None,
        sampling: str = "random",
        noise_centers: float = 0.0,
    ):
        """Applies input and target masking to an input tensor not representing a sequence

        Args:
            tensor: Input tensor.
            num_tokens: Number of tokens for each input in the tensor.
            num_views: Number of views to select.
            max_views: Maximum number of views for this modality.
            input_budget: Token budget for the input.
            target_budget: Token budget for the target.
            permutation: Optional permutation to use to select the views. Will only be used if
                no sampling is needed or if sampling is set to "random".
            centers: Tensor indicating the centers of the tokens for its posterior positional
                encoding. If not specified, use implicit values (e.g., grid for image).
            noise_centers: If > 0, sigma of zero-mean Gaussian noise added to centers (after
                sampling/padding) to break exact-value correlations from precision loss in
                transferred data.

        Returns:
            Dictionary containing the masked image tensor, the input mask, the target mask,
                and the decoder attention mask.
        """
        assert (
            num_views <= max_views
        ), f"num_views ({num_views}) should be less than or equal to max_views ({max_views})"

        # Use the provided permutation only if it is not None and the sampling is not plucker_fps
        # or if the sampling is plucker_fps and the mv_ordering_type is shared_random_plucker_fps
        if permutation is not None and (
            (sampling != "plucker_fps")
            or (sampling == "plucker_fps" and self.mv_ordering_type == "shared_random_plucker_fps")
        ):
            perm = permutation
        else:
            if sampling == "random":
                perm = torch.randperm(tensor.shape[0])
            elif sampling == "plucker_fps":
                assert centers is not None, "Centers must be provided for plucker_fps sampling"
                # For plucker_fps, we assume that the centers are Plucker rays of shape
                # (num_views, num_patches, plucker_dim) where plucker_dim is 6 for vanilla
                # Plucker coordinates and 8 if NDC coordinates are added.

                # Compute a unit norm vector indicating the direction from the camera
                # center to the object center
                camera_to_obj_dirs = torch.nn.functional.normalize(
                    centers[:, :, :3].mean(dim=1), dim=1
                )  # shape (num_views, 3)
                # Compute Gram matrix
                # Since the directions are unit norm, this is a cosine similarity matrix
                gram_matrix = torch.matmul(camera_to_obj_dirs, camera_to_obj_dirs.t())

                # Select best subset of views such that the directions are as far apart as possible
                # Here we use a greedy approach starting from a random view
                first_idx = random.randint(0, tensor.shape[0] - 1)
                selected_mask = torch.zeros(tensor.shape[0], dtype=torch.bool)
                selected_mask[first_idx] = 1

                selected_idxs = [first_idx]

                # In case the mv ordering type is shared_random_plucker_fps, we want to
                # use the same random seed for all modalities, so we consider all the views
                # in case other modalities have a higher number of views
                for _ in range(
                    1,
                    (
                        max_views
                        if self.mv_ordering_type == "shared_random_plucker_fps"
                        else num_views
                    ),
                ):
                    cost = gram_matrix[selected_idxs].sum(dim=0)
                    cost[selected_mask] = float("inf")
                    next_idx = int(torch.argmin(cost).item())
                    assert next_idx not in selected_idxs
                    selected_idxs.append(next_idx)
                    selected_mask[next_idx] = 1

                perm = torch.tensor(selected_idxs, dtype=torch.long)

                # Store the permutation to use them in other multiview modalities
                # if using shared_random_plucker_fps
                if self.mv_ordering_type == "shared_random_plucker_fps":
                    for mod_name in self.num_views:
                        self.view_permutations[mod_name] = perm

            else:
                raise ValueError(f"Invalid sampling method: {sampling}")

        # Get maximum number of tokens so that inputs can be collated in a batch
        max_num_tokens = num_tokens * max_views

        tensor = pad_tensor(tensor[perm[:num_views]], max_views - num_views)

        # Flatten tensor
        tensor = tensor.reshape(-1)

        if centers is not None:
            centers = pad_tensor(
                centers[perm[:num_views]], max_views - num_views, negative_pad=False
            )

            # Flatten centers
            centers = rearrange(centers, "... d-> (...) d")

        # Discard pad tokens (those with negative index)
        ids_shuffle = get_shuffled_non_pad_ids(tensor)

        # Unlike non_seq_mask, do not use gather as it would yield different sizes of input_mask
        # when num_views < max_views. Instead, allocate budget to non-pad IDs but keep masked
        # pad IDs and do not remove them
        input_mask = torch.ones(max_num_tokens, dtype=torch.bool)
        input_mask[ids_shuffle[:input_budget]] = 0

        if target_budget is None:
            # If target budget not specified, predict what is not in the input
            target_mask = input_mask.clone()
            target_mask[ids_shuffle] = ~input_mask[ids_shuffle]
        else:
            # If target budget specified, select non overlapping indices to mask wrt input
            target_mask = torch.ones(max_num_tokens, dtype=torch.bool)
            # Similarly to with input_mask, do not use gather as in non_seq_mask
            target_mask[ids_shuffle[input_budget : input_budget + target_budget]] = 0

        decoder_attention_mask = torch.zeros(max_num_tokens, dtype=torch.int)
        # Add arange with small values to have different value and retrieve the lowest value
        # (in this case 0, i.e., masked) of the lowest index (the first one)
        first_mask_token = torch.argmin(
            target_mask + torch.arange(target_mask.shape[0], device=target_mask.device) * 1e-6
        )
        decoder_attention_mask[first_mask_token] = (~target_mask).sum()  # Equiv. to target budget

        # There are some invalid IDs. Check that the indices are masked
        # Set a valid index to avoid embedding the indices from failing
        # Any value in [0, vocabulary_size] works and it doesn't matter which as the
        # tokens will be masked out and hence ignored. Choose 0 to be safe
        pad_ids = torch.where(tensor < 0)
        assert torch.all(input_mask[pad_ids]) and torch.all(target_mask[pad_ids])
        tensor[pad_ids] = 0

        view_numbers = torch.ones(max_views, dtype=torch.int) * -1
        view_numbers[:num_views] = perm[:num_views]

        return_dict = {
            "tensor": tensor,
            "input_mask": input_mask,
            "target_mask": target_mask,
            "decoder_attention_mask": decoder_attention_mask,
            "view_num": view_numbers,
        }

        if centers is not None:
            if noise_centers > 0:
                centers = centers + torch.randn_like(centers) * noise_centers
            return_dict["centers"] = centers

        return return_dict

    def multi_image_mask(
        self,
        tensor: torch.Tensor,
        num_tokens: int,
        num_views: int,
        max_views: int,
        input_budget: int,
        target_budget: Optional[int],
        permutation: Optional[torch.Tensor] = None,
        centers: Optional[torch.Tensor] = None,
        noise_centers: float = 0.0,
    ):
        """Applies input and target masking to a possibly non-tokenized input tensor

        Args:
            tensor: Input tensor
            num_tokens: Number of tokens for each input in the tensor
            input_budget: Token budget for the input
            target_budget: Token budget for the target
            centers: Tensor indicating the centers of the tokens for its posterior positional
                encoding. If not specified, use implicit values (e.g., grid for image).
            noise_centers: If > 0, sigma of zero-mean Gaussian noise added to centers (after
                view selection/padding) to break exact-value correlations from precision loss
                in transferred data.

        Returns:
            Dictionary containing the masked image tensor, the input mask, the target mask,
                and the decoder attention mask
        """
        if permutation is not None:
            perm = permutation
        else:
            # The leading dimension of a raw multiview image tensor is the number of views;
            # ``num_tokens`` is the number of patches within each view.
            perm = torch.randperm(tensor.shape[0])

        # Get maximum number of tokens so that inputs can be collated in a batch
        max_num_tokens = num_tokens * max_views

        tensor = pad_tensor(tensor[perm[:num_views]], max_views - num_views)

        if centers is not None:
            centers = pad_tensor(
                centers[perm[:num_views]], max_views - num_views, negative_pad=False
            )
            centers = rearrange(centers, "v d n_h n_w -> (v n_h n_w) d")

        # Discard pad tokens (those with negative index)
        non_pad_ids = torch.arange(num_tokens * num_views)
        perm = torch.randperm(non_pad_ids.shape[0])
        ids_shuffle = non_pad_ids[perm]

        # Unlike non_seq_mask, do not use gather as it would yield different sizes of input_mask
        # when num_views < max_views. Instead, allocate budget to non-pad IDs but keep masked
        # pad IDs and do not remove them
        input_mask = torch.ones(max_num_tokens, dtype=torch.bool)
        input_mask[ids_shuffle[:input_budget]] = 0

        if target_budget is None:
            # If target budget not specified, predict what is not in the input
            target_mask = input_mask.clone()
            target_mask[non_pad_ids] = ~input_mask[non_pad_ids]
        else:
            # If target budget specified, select non overlapping indices to mask wrt input
            target_mask = torch.ones(max_num_tokens, dtype=torch.bool)
            # Similarly to with input_mask, do not use gather as in non_seq_mask
            target_mask[ids_shuffle[input_budget : input_budget + target_budget]] = 0

        decoder_attention_mask = torch.zeros(max_num_tokens, dtype=torch.int)
        # Add arange with small values to have different value and retrieve the lowest value
        # (in this case 0, i.e., masked) of the lowest index (the first one)
        first_mask_token = torch.argmin(
            target_mask + torch.arange(target_mask.shape[0], device=target_mask.device) * 1e-6
        )
        decoder_attention_mask[first_mask_token] = (~target_mask).sum()  # Equiv. to target budget

        view_numbers = torch.ones(max_views, dtype=torch.int) * -1
        view_numbers[:num_views] = perm[:num_views]

        return_dict = {
            "tensor": tensor,
            "input_mask": input_mask,
            "target_mask": target_mask,
            "decoder_attention_mask": decoder_attention_mask,
            "view_num": view_numbers,
        }

        if centers is not None:
            if noise_centers > 0:
                centers = centers + torch.randn_like(centers) * noise_centers
            return_dict["centers"] = centers

        return return_dict

    def sequence_token_mask(
        self,
        seq_ids: Union[List[int], List[List[int]], torch.Tensor],
        max_tokens: int,
        input_budget: int,
        target_budget: Optional[int],
        keep_scheme: str,
    ):
        """Applies input and target masking to a sequence of tokens
        The keep probability is sampled from a cosine schedule and does not depend
        on the number of tokens in the sequence. If the keep probability results in a sequence
        that is too long, then it is lowered until the sequence is short enough.

        Args:
            seq_ids: Sequence ids
            max_tokens: Maximum number of tokens in the sequence
            input_budget: Token budget for the input
            target_budget: Token budget for the target
            keep_scheme: Scheme for sampling the keep probability
            vocab_offset: Offset to avoid overlap with sentinel tokens

        Returns:
            Dictionary containing the masked sequence tensor, the input mask, the target mask,
                and the decoder attention mask
        """
        if input_budget == 0:
            # If input budget is 0, treat it as if the whole sequence is completely masked
            _, target_seq_ids = span_masking(seq_ids, self.sentinel_to_id, keep_prob=0.0)
            input_seq_ids = []
        else:
            keep_prob = get_keep_prob(keep_scheme=keep_scheme)
            input_seq_ids, target_seq_ids = span_masking(
                seq_ids, self.sentinel_to_id, keep_prob=keep_prob
            )
            # Keep lowering the keep_prob while we are over-budget
            while len(input_seq_ids) > input_budget:
                keep_prob = keep_prob * self.keep_prob_decay_factor
                input_seq_ids, target_seq_ids = span_masking(
                    seq_ids, self.sentinel_to_id, keep_prob
                )

        # Span masking can add up to (max_tokens + 1) * 2 tokens for input + target
        max_length = (max_tokens + 1) * 2
        tensor = torch.ones(max_length, dtype=torch.int) * self.pad_id
        input_mask = torch.ones(max_length, dtype=torch.bool)
        target_mask = torch.ones(max_length, dtype=torch.bool)
        decoder_attention_mask = torch.zeros(max_length, dtype=torch.int)

        # Set input and input mask
        tensor[: len(input_seq_ids)] = torch.tensor(input_seq_ids, dtype=torch.int)
        input_mask[: len(input_seq_ids)] = 0

        if target_budget is None or len(target_seq_ids) <= target_budget:
            tensor[input_budget : input_budget + len(target_seq_ids)] = torch.tensor(
                target_seq_ids, dtype=torch.int
            )
            target_mask[input_budget : input_budget + len(target_seq_ids)] = 0
            decoder_attention_mask[input_budget : input_budget + len(target_seq_ids)] = 1
        else:
            # Randomly choose sentinel token.
            sentinel_indices = [
                i for i, token_id in enumerate(target_seq_ids) if token_id in self.sentinel_ids
            ]
            # If there is more than 1 sentinel, avoid sampling the very last one which indicates
            # the end of the sequence
            chosen_sentinel = np.random.randint(max(1, len(sentinel_indices) - 1))
            # If length starting at this token g.t. budget, truncate until budget is reached
            if len(target_seq_ids) - sentinel_indices[chosen_sentinel] >= target_budget:
                target_seq_ids = target_seq_ids[
                    sentinel_indices[chosen_sentinel] : sentinel_indices[chosen_sentinel]
                    + target_budget
                ]
            # Otherwise, select earliest sentinel token such that we don't go over budget
            # Note: We could also use the randomly chosen sentinel token,
            # but that would waste budget
            else:
                for idx in sentinel_indices:
                    if len(target_seq_ids) - idx <= target_budget:
                        target_seq_ids = target_seq_ids[idx:]
                        break

            tensor[input_budget : input_budget + len(target_seq_ids)] = torch.tensor(
                target_seq_ids, dtype=torch.int
            )
            target_mask[input_budget : input_budget + len(target_seq_ids)] = 0
            decoder_attention_mask[input_budget : input_budget + len(target_seq_ids)] = 1

        return {
            "tensor": tensor,
            "input_mask": input_mask,
            "target_mask": target_mask,
            "decoder_attention_mask": decoder_attention_mask,
        }

    def text_sequence_to_tokens(
        self,
        text_sequence: Union[str, List[str], Dict[str, str]],
        max_tokens: int,
        type_tok_keep_prob: float = 1.0,
        mod_info: Optional[Dict[str, Any]] = None,
    ) -> Union[List[int], List[List[int]]]:
        """Get text tokenizer IDs from a sequence specified as either a string
        or a list of strings to be fed to the text tokenizer.

        Args:
            sequence: Sequence, can be either a str or list of strings
            max_tokens: Maximum number of tokens in the sequence

        Returns:
            List of indices or list of lists of indices
        """
        assert (
            self.text_tokenizer is not None
        ), "Text tokenizer needs to be defined to encode text modalities"

        if isinstance(text_sequence, str):
            # Tokenize the sequence and get the ids
            seq_ids = self.text_tokenizer.encode(text_sequence).ids
            # Add EOS to all sequences
            seq_ids.append(self.eos_id)
            # Truncate sequence
            return seq_ids[:max_tokens]
        elif isinstance(text_sequence, list):
            # Tokenize the sequence chunks and get the ids
            encoded_seq_chunks = self.text_tokenizer.encode_batch(text_sequence)
            seq_ids: List[List[int]] = [seq.ids for seq in encoded_seq_chunks]
            # Add EOS as an extra chunk
            seq_ids.append([self.eos_id])
            # Truncate sequence to keep all chunks below max token length
            cumulative_token_count = np.cumsum(np.array([len(chunk) for chunk in seq_ids]))
            return [
                chunk
                for (chunk, token_count) in zip(seq_ids, cumulative_token_count)
                if token_count <= max_tokens
            ]
        elif isinstance(text_sequence, dict):
            # Only keep the specified captions for this modality if provided
            if mod_info is not None and "captions_to_keep" in mod_info:
                captions_to_keep = mod_info["captions_to_keep"]
                filtered_text_sequence = {
                    k: v for k, v in text_sequence.items() if k in captions_to_keep
                }
                text_sequence = filtered_text_sequence

            # No usable caption types left for this modality — treat as an empty caption
            # (e.g. metadata_text samples that only carry human_* fields when
            # captions_to_keep covers only the model-generated description fields).
            if not text_sequence:
                return [self.eos_id][:max_tokens]

            # Randomly sample a key from the dictionary
            key = random.choice(list(text_sequence.keys()))

            # If the first token is an extra token, store it and add it to the start
            # This will be preserved through span masking
            text = text_sequence[key]

            special_start = re.match(r"^v\d+=\d+", text)
            extra_token = None
            if special_start is not None:
                extra_token = special_start.group(0)
                if "palette" in key:
                    # No space after start token for palette
                    space = 0
                else:
                    # Assume the special token is followed by a space
                    space = 1

                text = text[len(extra_token) + space :]  # Remove the special token and space

            seq_ids = self.text_tokenizer.encode(text).ids

            if special_start is not None:
                assert extra_token is not None
                extra_token_id = self.text_tokenizer.token_to_id(extra_token)
                # Keep the extra token type_tok_keep_prob * 100 percent of the time
                if type_tok_keep_prob >= 1.0 or random.random() < type_tok_keep_prob:
                    seq_ids = [extra_token_id] + seq_ids

            if None in seq_ids:
                logger.error(f"Tokenization resulted in None IDs for text: {text}")
                logger.error(f"Tokenized IDs: {seq_ids}")
                logger.error(f"Special start token: {special_start}")
                raise ValueError(
                    f"One or more tokens in the text sequence '{text}' could not be "
                    "mapped to a token ID. Please check the tokenizer vocabulary."
                )

            # Add EOS to all sequences
            seq_ids.append(self.eos_id)
            # Truncate sequence
            return seq_ids[:max_tokens]
        else:
            raise ValueError(
                f"Invalid type for text sequence: {type(text_sequence)}. "
                "Expected str, list of str or dict."
            )

    def input_only_sequence_token_mask(
        self,
        emb_tensor: torch.Tensor,
        max_tokens: int,
        input_budget: int,
        keep_scheme: str,
    ):
        """Applies input masking to an sequence embedding tensor, target masking is not
        supported with sequence embeddings

        Args:
            emb_tensor: Sequence embedding tensor
            max_tokens: Maximum number of tokens in the sequence
            input_budget: Token budget for the input
            target_budget: Token budget for the target (unused for now)
            keep_scheme: Scheme for sampling the keep probability

        Returns:
            Dictionary containing the masked sequence embedding tensor, the input mask,
                the target mask, and the decoder attention mask
        """
        # Only supported as input modality now so ignore target seq_ids in span_masking

        # Make fake seq ids for sequence embeddings to reuse span_masking function
        fake_seq_ids = []
        emb_dict = {}
        id_num = len(self.sentinel_ids)
        emb_ind = 0
        while len(fake_seq_ids) < len(emb_tensor):
            if id_num not in self.sentinel_ids:  # replace with T5 sentinel_id
                fake_seq_ids.append(id_num)
                emb_dict[id_num] = emb_tensor[emb_ind, :]
                emb_ind += 1
            id_num += 1

        # Truncate sequence
        fake_seq_ids = fake_seq_ids[:max_tokens]

        # If input budget is 0, treat it as if the whole sequence is completely masked
        if input_budget == 0:
            fake_input_seq_ids, _ = span_masking(fake_seq_ids, self.sentinel_to_id, keep_prob=0.0)
            fake_input_seq_ids = []
        else:
            keep_prob = get_keep_prob(keep_scheme=keep_scheme)
            fake_input_seq_ids, _ = span_masking(fake_seq_ids, self.sentinel_to_id, keep_prob)
            # Keep lowering the keep_prob while we are over-budget
            while len(fake_input_seq_ids) > input_budget:
                keep_prob = keep_prob * self.keep_prob_decay_factor
                fake_input_seq_ids, _ = span_masking(fake_seq_ids, self.sentinel_to_id, keep_prob)

        # Span masking can add up to max_tokens tokens for input (as we ignore target)
        max_length = max_tokens
        tensor = torch.zeros((max_length, emb_tensor.shape[1]), dtype=torch.float32)
        input_mask = torch.ones(max_length, dtype=torch.bool)
        target_mask = torch.ones(max_length, dtype=torch.bool)
        decoder_attention_mask = torch.zeros(max_length, dtype=torch.int)

        # Put tensor values back based on the fake seq ids
        for i_, fake_id in enumerate(fake_input_seq_ids):
            if fake_id in self.sentinel_ids:
                tensor[i_, :] = torch.zeros_like(emb_tensor[0, :])
            else:
                tensor[i_, :] = emb_dict[fake_id]

        # Set input and input mask
        input_mask[: len(fake_input_seq_ids)] = 0

        return {
            "tensor": tensor,
            "input_mask": input_mask,
            "target_mask": target_mask,
            "decoder_attention_mask": decoder_attention_mask,
        }

    def __call__(self, mod_dict):
        """Applies input and target masking to a dictionary of modalities

        Args:
            mod_dict: Dictionary of modalities

        Returns:
            Dictionary containing the masked modalities
        """
        if self.sampling_weights is not None:
            # Sample masking scheme according to a list of weights
            dir_idx = int(torch.multinomial(self.sampling_weights, 1).item())
        else:
            # Randomly sample masking scheme
            dir_idx = random.randint(0, self.num_dirichlets - 1)

        dirichlet_dict_key = None
        if self.dirichlet_dict is not None:
            mod_missing = []
            for mod in self.subset_modalities_missing:
                if not mod_dict.get(f"{mod}.is_sample"):
                    mod_missing.append(mod)
            dirichlet_dict_key = tuple(sorted(mod_missing))

        # Set max tokens for iteration The number of views used is also sampled here
        self.compute_max_tokens(mod_dict, dirichlet_dict_key)
        max_tokens_original = self.max_tokens.clone()

        if dirichlet_dict_key is not None:
            min_tokens_per_sample = self.dirichlet_dict[dirichlet_dict_key]["min_tokens_per_sample"]
        else:
            min_tokens_per_sample = self.min_tokens_per_sample

        self.max_tokens = (
            self.max_tokens - min_tokens_per_sample["input"] - min_tokens_per_sample["target"]
        )

        # Get where there have been too many min tokens requested (so max_tokens is negative)
        negative_max_tokens = self.max_tokens.clamp(max=0)

        # Now remove these from the min inputs/targets to the point we can satisfy constraints
        min_inputs_per_sample = min_tokens_per_sample["input"] + negative_max_tokens
        negative_inputs = min_inputs_per_sample.clamp(max=0)
        min_targets_per_sample = min_tokens_per_sample["target"] + negative_inputs

        assert (min_targets_per_sample >= 0).all()

        # Now tokens should be properly distributed, so clean up any negatives
        self.max_tokens = self.max_tokens.clamp(min=0)
        min_inputs_per_sample = min_inputs_per_sample.clamp(min=0)
        min_targets_per_sample = min_targets_per_sample.clamp(min=0)

        input_token_budget = self.compute_input_token_budget(
            dir_idx=dir_idx,
            min_inputs_per_sample=min_inputs_per_sample,
            dirichlet_dict_key=dirichlet_dict_key,
        )

        self.set_view_orders(
            input_token_budget=input_token_budget,
            mod_dict=mod_dict,
            missing_modalities=dirichlet_dict_key,
        )

        target_token_budget = self.compute_target_token_budget(
            input_token_budget=input_token_budget,
            mod_dict=mod_dict,
            dir_idx=dir_idx,
            min_targets_per_sample=min_targets_per_sample,
            dirichlet_dict_key=dirichlet_dict_key,
        )

        if not torch.all(
            torch.tensor(input_token_budget) + torch.tensor(target_token_budget)
            <= max_tokens_original
        ):
            logger.debug("Input + target tokens exceed maximum tokens for at least one modality")

        if dirichlet_dict_key is not None:
            missing_indices = sorted(self.mod2idx[mod_name] for mod_name in dirichlet_dict_key)
            for idx in missing_indices:
                input_token_budget = input_token_budget[:idx] + [0] + input_token_budget[idx:]
                target_token_budget = target_token_budget[:idx] + [0] + target_token_budget[idx:]

        masked_mod_dict = {}
        for (mod_name, mod_info), input_budget, target_budget in zip(
            self.modality_info.items(), input_token_budget, target_token_budget
        ):
            keep_scheme = "random" if ("keep" not in mod_info) else mod_info["keep"][dir_idx]
            type_tok_keep_prob = (
                1.0
                if "type_tok_keep_prob" not in mod_info
                else mod_info["type_tok_keep_prob"][dir_idx]
            )
            mask_type_tok = (
                True if "mask_type_tok" not in mod_info else mod_info["mask_type_tok"][dir_idx]
            )
            masked_mod_dict[mod_name] = self.mask_modality(
                mod_type=mod_info["type"],
                mod_dict=mod_dict,
                mod_name=mod_name,
                mod_info=mod_info,
                input_budget=input_budget,
                target_budget=target_budget,
                keep_scheme=keep_scheme,
                type_tok_keep_prob=type_tok_keep_prob,
                mask_type_tok=mask_type_tok,
            )

        self.postprocess_unposed_modalities(masked_mod_dict)

        return masked_mod_dict

    def mask_modality(
        self,
        mod_type: str,
        mod_dict: Dict[str, Any],
        mod_name: str,
        mod_info: Dict[str, Any],
        input_budget: int,
        target_budget: Optional[int],
        keep_scheme: str,
        type_tok_keep_prob: float,
        mask_type_tok: bool,
    ):
        # Renamed modality types wrt 4M
        # img -> non_seq (Not a sequence and using individual patch masking, not span masking
        #                 and possibly with pad tokens already)
        #     -> multi_img (Multiview version of img)
        # seq -> seq_text (Sequence of text strings)
        # seq_emb -> input_only_seq_token (Sequence of tokens only used as input)
        # multi_non_seq is a new modality type extending non_seq to multiple views
        # pose is a new modality type for pose tokens
        # identity is a new modality type that does not apply any masking
        mod_name_load = mod_name if mod_name in mod_dict else get_transform_key(mod_name)

        if mod_type == "non_seq":
            return self.non_seq_mask(
                tensor=mod_dict[mod_name_load],
                num_tokens=mod_info["max_tokens"],
                input_budget=input_budget,
                target_budget=target_budget,
                centers=mod_dict.get(f"{mod_name_load}.centers"),
                noise_centers=mod_info.get("noise_centers", 0.0),
            )
        elif mod_type == "multi_non_seq":
            return self.multi_non_seq_mask(
                tensor=mod_dict[mod_name_load],
                num_tokens=mod_info["max_tokens"],
                num_views=self.num_views[mod_name],
                max_views=mod_info["max_views"],
                input_budget=input_budget,
                target_budget=target_budget,
                permutation=self.view_permutations[mod_name],
                centers=mod_dict.get(f"{mod_name_load}.centers"),
                sampling=mod_info.get("sampling", "random"),
                noise_centers=mod_info.get("noise_centers", 0.0),
            )
        elif mod_type == "multi_img":
            # multi_img is mostly implemented just for raw_image-like modalities
            # since this requires operating on new arrays based on the number of tokens and
            # not the tensor itself, which has not yet been tokenized
            return self.multi_image_mask(
                tensor=mod_dict[mod_name_load],
                num_tokens=mod_info["max_tokens"],
                num_views=self.num_views[mod_name],
                max_views=mod_info["max_views"],
                input_budget=input_budget,
                target_budget=target_budget,
                permutation=self.view_permutations[mod_name],
                centers=mod_dict.get(f"{mod_name_load}.centers"),
                noise_centers=mod_info.get("noise_centers", 0.0),
            )
        # text and seq_tokens use the same mask after converting input to seq_ids
        elif mod_type == "seq_text":
            # Get sequence IDs from strings of text
            max_tokens = mod_info["max_tokens"]
            seq_ids = self.text_sequence_to_tokens(
                text_sequence=mod_dict[mod_name_load],
                max_tokens=max_tokens,
                type_tok_keep_prob=type_tok_keep_prob,
                mod_info=mod_info,
            )

            return self.sequence_token_mask(
                seq_ids=seq_ids,
                max_tokens=max_tokens,
                input_budget=input_budget,
                target_budget=target_budget,
                keep_scheme=keep_scheme,
            )
        elif mod_type == "seq_token":
            # Check if any space is allocated to sentinel tokens and other special tokens
            # Avoid overlap with sentinel tokens (needs to be subtracted after decoding)
            seq_ids = mod_dict[mod_name_load] + mod_info.get("vocab_offset", 0)

            return self.sequence_token_mask(
                seq_ids=seq_ids,
                max_tokens=mod_info["max_tokens"],
                input_budget=input_budget,
                target_budget=target_budget,
                keep_scheme=keep_scheme,
            )
        elif mod_type == "input_only_seq_token":
            return self.input_only_sequence_token_mask(
                mod_dict[mod_name_load],
                max_tokens=mod_info["max_tokens"],
                input_budget=input_budget,
                keep_scheme=keep_scheme,
            )
        elif mod_type == "identity":
            return {
                "tensor": mod_dict[mod_name_load],
            }
        else:
            raise ValueError(f"Invalid modality type {mod_type} for modality {mod_name}")

    def set_view_orders(self, input_token_budget, mod_dict, missing_modalities=None):
        # Get the number of views available for each modality
        num_available_views = {}
        for mod_name in self.mv_modalities:
            mod_name_load = mod_name if mod_name in mod_dict else get_transform_key(mod_name)
            num_available_views[mod_name] = mod_dict[mod_name_load].shape[0]

        missing_modalities = set(missing_modalities or ())
        present_modalities = [
            mod_name for mod_name in self.modality_info if mod_name not in missing_modalities
        ]
        input_budget_by_modality = dict(zip(present_modalities, input_token_budget))

        shared_random_permutations = None
        if self.mv_ordering_type == "shared_random":
            # Share view ordering across modalities with the same number of views. Raw RGB is
            # intentionally reduced to one view by RGBTransform while token modalities retain
            # their 20-view render set, so one global permutation would be invalid here.
            # Use torch (not np.random) so the returned permutation is a torch
            # tensor — `multi_non_seq_mask` does `view_numbers[:n] = perm[:n]`
            # against a torch.IntTensor, which only accepts torch input.
            shared_random_permutations = {
                n_views: torch.randperm(n_views) for n_views in set(num_available_views.values())
            }

        # Set the view permutations for the mv modalities. We do this here as we need to know
        #   what views would be present for the unposed modalities and hence what views we can
        #   predict poses for
        #
        # Note that we could still get some views that have no tokens present due to not enough
        #   sampling budget. This could harm pose prediction as it would become ill-posed.
        #   think this would be annoying to deal with, so we just ignore it for now.
        #   If performance is not good, we can implement this check.
        # An alternative is to add another sampling schedule with the unposed views + pose
        #   modalities more heavily weighted. This could help performance but needs to be tested.
        self.view_permutations = {}
        self.unposed_views_present = set()
        for mod_name in self.modality_info.keys():
            if mod_name in self.num_views:
                mod_name_load = mod_name if mod_name in mod_dict else get_transform_key(mod_name)
                n_available = mod_dict[mod_name_load].shape[0]

                view_permutation = {
                    # Randomly sample the view order per modality
                    "per_modality_random": torch.randperm(n_available),
                    # Use the same view permutation for modalities with the same view count
                    "shared_random": (
                        shared_random_permutations[n_available]
                        if shared_random_permutations is not None
                        else None
                    ),
                    # Use the original ordering e.g. 0, 1, 2, ..., n_views - 1
                    "fixed": torch.arange(n_available),
                    "shared_random_plucker_fps": None,
                }[self.mv_ordering_type]

                self.view_permutations[mod_name] = view_permutation

                # We only care about unposed views that have at least some tokens present
                if (
                    mod_name in self.unposed_mv_modalities
                    and input_budget_by_modality.get(mod_name, 0) > 0
                ):
                    if self.mv_ordering_type == "shared_random_plucker_fps":
                        view_permutation = torch.randperm(mod_dict[mod_name_load].shape[0])
                    assert view_permutation is not None
                    unposed_views_used = view_permutation[: self.num_views[mod_name]]
                    self.unposed_views_present.update(unposed_views_used)

        self.fixed_unposed_view_ordering = list(self.unposed_views_present)

        if self.mv_ordering_type in ["per_modality_random", "shared_random"]:
            random.shuffle(self.fixed_unposed_view_ordering)
        elif self.mv_ordering_type == "fixed":
            # If fixed, we need to sort the unposed views in ascending order
            self.fixed_unposed_view_ordering.sort()
        else:
            raise ValueError(f"Invalid mv_ordering_type {self.mv_ordering_type}")

    def compute_input_token_budget(
        self, dir_idx, min_inputs_per_sample=None, dirichlet_dict_key=None
    ):
        if self.input_tokens_range is not None:
            num_input_tokens = random.randint(*self.input_tokens_range)
            if min_inputs_per_sample is not None:
                num_input_tokens -= min_inputs_per_sample.sum().item()
                assert (
                    num_input_tokens + min_inputs_per_sample.sum().item()
                ) > 0, "0 input tokens!"

            input_token_budget = self.input_token_budget(
                num_input_tokens, dir_idx, dirichlet_dict_key
            )
            if min_inputs_per_sample is not None:
                input_token_budget = (
                    torch.tensor(input_token_budget) + min_inputs_per_sample
                ).tolist()

            assert sum(input_token_budget) > 0, "At least one input token must be sampled"
            return input_token_budget
        else:
            assert self.max_tokens is not None
            return self.max_tokens.tolist()

    def compute_target_token_budget(
        self,
        input_token_budget,
        mod_dict,
        dir_idx,
        min_targets_per_sample=None,
        dirichlet_dict_key=None,
    ):
        num_target_tokens = (
            random.randint(*self.target_tokens_range)
            if self.target_tokens_range is not None
            else None
        )

        if num_target_tokens is not None and min_targets_per_sample is not None:
            num_target_tokens -= min_targets_per_sample.sum().item()
            assert (num_target_tokens + min_targets_per_sample.sum().item()) > 0, "0 target tokens!"

        if num_target_tokens is not None:
            assert self.max_tokens is not None
            # Here we set the max tokens for pose based on the number of unposed views present
            # Pose is an output only modality, so its fine to do this here
            if "pose" in mod_dict:
                pose_idx = [
                    x for x in self.modality_info.keys() if x not in dirichlet_dict_key
                ].index("pose")
                self.max_tokens[pose_idx] = (
                    len(self.unposed_views_present) * self.modality_info["pose"]["max_tokens"]
                )

            target_token_budget = self.target_token_budget(
                input_token_budget, num_target_tokens, dir_idx, dirichlet_dict_key
            )
            if min_targets_per_sample is not None:
                target_token_budget = (
                    torch.tensor(target_token_budget) + min_targets_per_sample
                ).tolist()

            return target_token_budget
        else:
            return [None] * self.num_modalities

    def postprocess_unposed_modalities(self, masked_mod_dict: Dict[str, Any]) -> Dict[str, Any]:
        if self.unposed_mv_modalities:
            final_unposed_view_ordering = self.fixed_unposed_view_ordering + [-1] * (
                self.max_unposed_views - len(self.fixed_unposed_view_ordering)
            )

            final_unposed_view_ordering = torch.LongTensor(final_unposed_view_ordering)

            # Add the final unposed view ordering to the unposed mv modalities
            for mod_name in self.unposed_mv_modalities:
                masked_mod_dict[mod_name]["unposed_view_ordering"] = final_unposed_view_ordering

            if "pose" in masked_mod_dict:
                # Add the final unposed view ordering to the pose modality
                masked_mod_dict["pose"]["unposed_view_ordering"] = final_unposed_view_ordering

        return masked_mod_dict


def get_keep_prob(keep_scheme: str) -> float:
    """Get keep probability from a given keeping scheme

    Args:
        keep_scheme: random (Unif~[0,1]), all (1) or binary (0 or 1 with equal probability)

    Raises:
        ValueError: If keep scheme is not one of the available ones

    Returns:
        The keep probability, a float in [0, 1]
    """
    if keep_scheme == "random":
        return sample_uniform(0, 1)
    elif keep_scheme == "all":
        return 1.0
    elif keep_scheme == "binary":
        return random.choice([0.0, 1.0])
    else:
        raise ValueError(f"Invalid keep scheme for sequence masking: {keep_scheme}")


def sample_uniform(min_val: float = 0, max_val: float = 1) -> float:
    """Sample a value from a uniform distribution between min_val and max_val

    Args:
        min_val: Minimum value
        max_val: Maximum value

    Returns:
        Sampled value
    """

    return random.uniform(min_val, max_val)


def span_masking(
    sequence: Union[List[int], torch.Tensor, List[List[int]]],
    sentinel_to_id: Dict[int, int],
    keep_prob: float,
) -> Tuple[List[int], List[int]]:
    """Span masking for a sequence or chunk

    Args:
        sequence: Sequence to mask
        sentinel_to_id: Mapping from sentinel to id
        keep_prob: Probability of keeping a token

    Returns:
        Masked input sequence and masked target sequence
    """
    sequence_length = len(sequence)
    # 0 for keep, 1 for mask
    masks = torch.where(torch.rand(sequence_length) <= keep_prob, 0, 1).bool().tolist()

    input_sequence = []
    target_sequence = []

    prev_mask = False
    sentinel_count = 0
    for token, mask in zip(sequence, masks):
        if mask:
            if not prev_mask:
                sentinel_count += 1
                input_sequence.append(sentinel_to_id[sentinel_count])
                target_sequence.append(sentinel_to_id[sentinel_count])
            prev_mask = True

            if isinstance(token, list):
                # Treat as chunk
                target_sequence.extend(token)
            else:
                target_sequence.append(token)
        else:
            prev_mask = False
            if isinstance(token, list):
                # Treat as chunk
                input_sequence.extend(token)
            else:
                input_sequence.append(token)

    target_sequence.append(sentinel_to_id[sentinel_count + 1])
    return input_sequence, target_sequence


def pad_tensor(tensor: torch.Tensor, pad_size: int, negative_pad=True):
    if pad_size > 0:
        pad = repeat(
            -torch.ones_like(tensor[0]) if negative_pad else torch.zeros_like(tensor[0]),
            "... -> pad_size ...",
            pad_size=pad_size,
        )
        return torch.cat([tensor, pad])
    return tensor


def get_shuffled_non_pad_ids(tensor: torch.Tensor) -> torch.Tensor:
    non_pad_ids = torch.where(tensor >= 0)[0]
    perm = torch.randperm(len(non_pad_ids))
    return non_pad_ids[perm]
