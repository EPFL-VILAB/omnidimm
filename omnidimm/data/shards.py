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
Unified dataloader for the different datasets.

Code adapted from:
https://github.com/apple/ml-4m/blob/main/fourm/data/unified_datasets.py
"""

import copy
import glob
import io
import json
import os
import re
import tarfile
import time
from functools import partial
from itertools import cycle
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional
from urllib.parse import urlparse

import boto3
import braceexpand
import numpy as np
import torch
import webdataset as wds
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig
from PIL import Image
from torch.utils.data import IterableDataset
from torch.utils.data._utils.collate import default_collate
from torchvision import transforms
from webdataset.handlers import reraise_exception, warn_and_continue
from webdataset.shardlists import expand_source

from ..utils.distributed import get_rank, get_world_size

from .transforms import IdentityTransform


def list_files_from_path(path, pattern):
    """List files matching a regex pattern from a local path or s3:// URI."""
    if path.startswith("s3://"):
        parsed = urlparse(path)
        bucket = parsed.netloc
        prefix = parsed.path.lstrip("/") + "/"

        s3_client = boto3.client(
            "s3",
            endpoint_url=os.environ.get("AWS_S3_ENDPOINT"),
            aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
        )
        paginator = s3_client.get_paginator("list_objects_v2")

        files = []
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            if "Contents" in page:
                for obj in page["Contents"]:
                    filename = os.path.basename(obj["Key"])
                    if re.match(pattern, filename):
                        files.append(filename)
        return files
    # Local filesystem
    return [f for f in os.listdir(path) if re.match(pattern, f)]


def build_wds_fm_pretraining_dataloader(
    multimodal_dataset_root: str,
    dataset_name: str,
    split: str,
    shard_pattern: str,
    modalities: List[str],
    modality_info: DictConfig,
    modality_transforms: DictConfig,
    masking: DictConfig,
    modality_name_map: Mapping,
    seed: int,
    shuffle_shards: bool,
    shuffle: bool,
    shuffle_buffer_load: int,
    n_repeats: int,
    shuffle_buffer_repeat: int,
    augmentations_enabled: bool,
    augmentations_file_name: Optional[str] = None,
    num_workers: Optional[int] = None,
    prefetch_factor: int = 2,
    batch_size: Optional[int] = None,
    epoch_size: Optional[int] = None,
    deterministic: bool = False,
    data_transform: Optional[DictConfig] = None,
    data_filter_list: Optional[List[str]] = None,
    shard_allowlist: Optional[List[str]] = None,
    restrict_shards_to_filter: bool = False,
    shard_index_subset: str = "cap3d_filtered",
    single_pass: bool = False,
    max_shards: Optional[int] = None,
    debug: bool = False,
    use_node_local_cache: bool = False,
    **kwargs,
):
    """Builds the WebDataset FourM pre-training dataloader based on the given arguments.

    Args:
        multimodal_dataset_root: Path to the multimodal dataset.
        dataset_name: Name of the dataset.
        split: Dataset split (train, val, test).
        shard_pattern: Pattern for the shard files.
        modalities: List of all modalities to be used.
        modality_info: Dictionary containing information about the modalities.
        modality_transforms: Dictionary containing the transforms for each modality.
        masking: Dictionary describing the masking operation.
        modality_name_map: Dictionary specifying a mapping from modality
            folder names to arbitrary other names.
        seed: Random seed.
        shuffle_shards: Whether to shuffle the shards.
        shuffle: Whether to shuffle the samples of each shard.
        shuffle_buffer_load: Shuffle buffer size when loading samples
            from tar files (first shuffle).
        n_repeats: Number of times to repeat each sample.
        shuffle_buffer_repeat: Shuffle buffer size after repeating samples (second shuffle).
        augmentations_enabled: Whether to use augmentations.
        augmentations_file_name: Path to the JSON file containing the pre-computed
            augmentation settings.
        num_workers: Number of workers.
        batch_size: Batch size.
        epoch_size: Number of samples per "epoch". (Here, epoch refers to an interrupted
            training loop without evaluation or checkpointing).
        deterministic: Whether to use deterministic shuffling.
        data_transform: Dictionary describing the data transformation operation.
        data_filter_list: List of keys to filter the dataset.
        shard_allowlist: Explicit list of shard basenames (``shard-00035.tar``) to read.
            Everything else in the split is ignored. Takes precedence over
            `restrict_shards_to_filter`.
        restrict_shards_to_filter: When True and `data_filter_list` is set, resolve the
            shards holding those UIDs from the checked-in UID -> shard index
            (`slmm.data.indices`) and read only those. Turns a filtered load from
            "scan the split until a wanted UID turns up" into a direct lookup.
        shard_index_subset: Dataset subset whose UID -> shard index to consult
            (only used by `restrict_shards_to_filter`).
        single_pass: Whether to iterate over the dataset only once.
        debug: Whether to use debug mode (1 worker, no prefetch).

    Returns:
        FourM pre-training dataloader as a WebDataset DataLoader.
    """

    data_split_path = os.path.join(multimodal_dataset_root, dataset_name, split)

    # Skip directory checks for S3 paths (os.path.isdir doesn't work with S3 URLs)
    if not data_split_path.startswith("s3://"):
        if not os.path.isdir(data_split_path):
            raise ValueError(f"Data path {data_split_path} does not exist or is not a directory.")
        else:
            # Check that all the shards for each modality exist
            all_modalities_exist = True
            for mod in modalities:
                if not os.path.isdir(os.path.join(data_split_path, mod)):
                    all_modalities_exist = False
                    logger.error(f"Modality {mod} does not exist in {data_split_path}")

            if not all_modalities_exist:
                raise ValueError(f"Not all modalities {modalities} exist in {data_split_path}")

    transforms_dict = {}

    modality_paths = {mod: modality_info[mod].get("path", None) or mod for mod in modalities}
    for mod in modalities:
        if mod in modality_transforms:
            transforms_dict[mod] = instantiate(modality_transforms[mod])
        if modality_info[mod].get("requires_centers", False):
            # If the modality has a different name for the centers attribute, specify it in the
            # modalities.yaml config, e.g., raw_rgb has different centers based on the resolution
            # and patch size
            modality_paths[mod + ".centers"] = mod + modality_info[mod].get(
                "centers_name", ".centers"
            )
        if modality_info[mod].get("is_subset", False):
            modality_paths[mod + ".is_sample"] = mod + ".is_sample"
            print(f"ALERT: {mod} is a subset modality!")

    # Expected-key shard builds carry an ``is_sample`` flag for every selected modality, not only
    # the historical metadata/TRELLIS subset entries.  Make those flags visible to UnifiedMasking
    # when the caller explicitly opts into subset-aware masking, while leaving default/legacy
    # loaders unchanged for shards that do not contain the extra field.
    missing_presence_modalities = []
    if masking is not None:
        missing_presence_modalities = list(masking.get("subset_modalities_missing", []) or [])
    for mod in missing_presence_modalities:
        if mod in modalities and mod + ".is_sample" not in modality_paths:
            modality_paths[mod + ".is_sample"] = mod + ".is_sample"

    logger.info(f"List of modalities for the {split} split: {modalities}")

    # If we are using augmentations, we default to pre-computed augmentation settings
    if augmentations_enabled:
        assert augmentations_file_name is not None
        assert os.path.isfile(augmentations_file_name)
        with open(augmentations_file_name, "r") as f:
            transforms_dict["augmentation_settings"] = json.load(f)

    # Webdatasets always adds __key__ to the dictionary,
    # so we add a transform that does nothing with it
    transforms_dict["__key__"] = IdentityTransform()

    transforms_list = []
    if data_transform is not None:
        transforms_list.append(instantiate(data_transform, transforms_dict=transforms_dict))

    transforms_list.append(instantiate(masking))

    # From Python format string to bash-like wildcard
    # E.g.: shard-%05d.tar -> shard-{00000-99999}.tar
    regex_digit_pattern = r"%0(\d+)d"
    num_digits = re.findall(regex_digit_pattern, shard_pattern)
    assert len(num_digits) == 1, "Only one digit supported in shard pattern"

    # Resolve an explicit shard allowlist (or None = "read every shard"). Scanning the
    # whole split to find a handful of UIDs is the dominant cost of a filtered load
    # (notebooks, targeted evals): the shard source picks shards at random and
    # `data_filter_list` is applied *per sample*, so every shard that happens not to hold
    # a wanted UID is opened, streamed and thrown away — minutes before the first sample
    # appears. `slmm/data/indices` maps UID -> shard, turning that into a direct lookup.
    resolved_shards = resolve_shard_allowlist(
        shard_allowlist=shard_allowlist,
        data_filter_list=data_filter_list,
        restrict_shards_to_filter=restrict_shards_to_filter,
        split=split,
        subset=shard_index_subset,
    )

    if resolved_shards is not None:
        # Explicit shard list — skip the per-modality shard scan entirely (on S3 that is
        # one paginated LIST per modality, ~20 round trips, for a number we don't need).
        logger.info(
            f"Restricting the {split} shard list to {len(resolved_shards)} shard(s) "
            f"({', '.join(resolved_shards)})"
        )
        wds_data_source = [
            os.path.join(data_split_path, "[" + ",".join(modalities) + "]", shard)
            for shard in resolved_shards
        ]
    else:
        num_shards_list = [
            len(
                list_files_from_path(
                    os.path.join(data_split_path, modality),
                    r"shard-(.*?).tar",
                )
            )
            for modality in modalities
        ]

        for i, m in enumerate(modalities):
            print(f"Found {num_shards_list[i]} shards for modality {m} in {data_split_path}")

        num_shards = set(num_shards_list)

        if max_shards is None:
            assert (
                len(num_shards) == 1
            ), f"Different modalities have different number of shards, {num_shards}"
            num_shards = list(num_shards)[0]
        else:
            assert all(
                x >= max_shards for x in num_shards
            ), "Number of shards in at least one modality is less than max_shards"
            num_shards = max_shards

        num_digits = int(num_digits[0])
        if num_shards == 0:
            raise ValueError(f"No shards were found in {data_split_path} ")
        elif num_shards == 1:
            # Brace expand doesn't work with a single entry
            shard_wildcard = re.sub(
                regex_digit_pattern,
                "0" * num_digits,
                shard_pattern,
            )
        else:
            shard_wildcard = re.sub(
                regex_digit_pattern,
                "{" + "0" * num_digits + ".." + str(num_shards - 1).zfill(num_digits) + "}",
                shard_pattern,
            )

        # Achieve wildcard in
        # https://github.com/apple/ml-4m/blob/main/cfgs/default/4m/data/cc12m%2Bcoyo%2Bc4/main/mix_mod21_all2allmix_rgb2all_capT5bias_C4.yaml#L28
        # while easily adapting to variable number of modalities and shard patterns
        wds_data_source = os.path.join(
            data_split_path,
            "[" + ",".join(modalities) + "]",  # [modality_1,modality_2]
            shard_wildcard,
        )

    logger.info(f"Using local cache: {use_node_local_cache}")

    if use_node_local_cache:
        local_urls = build_local_wds_pattern(
            data_split_path, modalities, shard_allowlist=resolved_shards
        )
        print("Using local URLs:", local_urls)
        shard_source = wds.shardlists.ResampledShards(local_urls)
    elif single_pass:
        # Create a finite list of shards
        shard_source = wds.shardlists.SimpleShardList(wds_data_source)

        # Disable sample repetition for a single pass
        if n_repeats != 1:
            logger.warning(
                "n_repeats is forced to be 1 when using single_pass=True. "
                f"Was {n_repeats}, now setting to 1."
            )
            n_repeats = 1
    else:
        # Infinitely sample shards from the shard list with replacement.
        # Each worker is seeded independently.
        if shuffle_shards:
            if deterministic:
                shard_source = wds.shardlists.ResampledShards(
                    wds_data_source, deterministic=True, seed=seed
                )
            else:
                shard_source = wds.shardlists.ResampledShards(wds_data_source)
        else:
            shard_source = partial(cycle_shards, wds_data_pattern=wds_data_source)

    if deterministic:
        first_shuffle = (
            wds.filters.detshuffle(shuffle_buffer_load, seed=seed) if shuffle else map(identity)
        )
        second_shuffle = (
            wds.filters.detshuffle(shuffle_buffer_repeat, seed=seed)
            if n_repeats > 1
            else map(identity)
        )
        node_split = wds.shardlists.split_by_node
        worker_split = wds.shardlists.split_by_worker
    else:
        first_shuffle = wds.filters.shuffle(shuffle_buffer_load) if shuffle else map(identity)
        second_shuffle = (
            wds.filters.shuffle(shuffle_buffer_repeat) if n_repeats > 1 else map(identity)
        )
        node_split = map(identity)
        worker_split = map(identity)

    if use_node_local_cache:
        # No splitting by node or worker when using local cache
        node_split = map(identity)
        worker_split = map(identity)

    datapipe = wds.pipeline.DataPipeline(
        shard_source,
        node_split,
        worker_split,
        # Extract individual samples from single or multi-modal tar files
        partial(
            multi_tarfile_samples,
            modality_name_map=modality_name_map,
            key_filter=data_filter_list,
        ),
        # Shuffle with a buffer of given size ; This shuffles the shards
        first_shuffle,
        logging_decode(
            wds_decoder, handler=warn_and_continue
        ),  # Decode from bytes to PIL images, numpy arrays, etc.
        (
            wds.filters.compose(partial(repeat_fn, n_repeats=n_repeats))
            if n_repeats > 1
            else map(identity)
        ),  # Repeats each sample n times -> A A A B B B C C C ...
        # Shuffle again with a buffer of given size ; This shuffles the samples in memory
        second_shuffle,
        # These are horrible for speed. I think it should be ok to remove them for now
        # given that each rank has its own seed
        logging_map(
            remove_extensions, handler=warn_and_continue
        ),  # Remove "file extensions" from dictionary keys
        logging_map(filter_metadata, handler=warn_and_continue),  # Remove non-task keys
        logging_map(
            tok_to_int64, handler=warn_and_continue
        ),  # Convert pre-computed tokens to int64
        # Rename modalities to their corresponding names in modality_paths
        logging_map(
            partial(rename_modalities, modality_paths=modality_paths), handler=warn_and_continue
        ),
        logging_map(
            transforms.Compose(transforms_list), handler=warn_and_continue
        ),  # Apply data augmentation and masking
        (
            # Partial = true if the split is not train, meaning that it's possible to
            # return incomplete batches at the end of the dataset
            wds.filters.batched(
                batch_size,
                collation_fn=default_collate,
                partial=split != "train",
            )
            if batch_size is not None
            else map(identity)
        ),  # Batching
    )

    if not single_pass:
        if debug:
            logger.warning("Setting 0 workers and no prefetch to facilitate debugging")
            return wds.compat.WebLoader(
                datapipe, num_workers=0, prefetch_factor=None, batch_size=None, pin_memory=True
            )

    if epoch_size is not None:
        batch_size_iter = batch_size if batch_size is not None else 1
        num_workers_iter = num_workers if num_workers is not None and num_workers else 1
        datapipe = datapipe.with_epoch(
            epoch_size // (get_world_size() * num_workers_iter * batch_size_iter)
        )  # Pre-define iterator length

        if batch_size is not None:
            # Perform multi-threaded dataloading
            return wds.compat.WebLoader(
                datapipe,
                num_workers=num_workers,
                batch_size=None,
                prefetch_factor=prefetch_factor if num_workers and num_workers > 0 else None,
                pin_memory=True if num_workers and num_workers > 0 else False,
                persistent_workers=True if num_workers and num_workers > 0 else False,
            )
        else:
            return datapipe
    else:
        return datapipe


def resolve_shard_allowlist(
    shard_allowlist: Optional[List[str]] = None,
    data_filter_list: Optional[List[str]] = None,
    restrict_shards_to_filter: bool = False,
    split: str = "test",
    subset: str = "cap3d_filtered",
) -> Optional[List[str]]:
    """Resolve the set of shard basenames to read, or None for "every shard".

    Either an explicit `shard_allowlist`, or — when `restrict_shards_to_filter` is set —
    the shards holding the UIDs in `data_filter_list`, looked up in the checked-in
    UID -> shard index (see README_DATA.md). Shard partitioning is by UID
    and identical across modalities, so one shard name is correct for every modality.
    """
    if shard_allowlist:
        return sorted({os.path.basename(s) for s in shard_allowlist})
    if not restrict_shards_to_filter:
        return None
    if not data_filter_list:
        logger.warning(
            "restrict_shards_to_filter=True but data_filter_list is empty — "
            "falling back to the full shard list."
        )
        return None

    from .indices.shard_index import shard_index

    index = shard_index(split, subset)
    shards, missing = set(), []
    for uid in data_filter_list:
        shard = index.get(uid)
        if shard is None:
            missing.append(uid)
        else:
            shards.add(shard)

    if not shards:
        raise ValueError(
            f"none of the {len(data_filter_list)} filter UIDs are in the {subset}/{split} "
            f"shard index (e.g. {data_filter_list[:3]}) — pass shard_allowlist explicitly, "
            "set restrict_shards_to_filter=False, or rebuild the index for this subset."
        )
    if missing:
        # Loud, because these UIDs become unreachable: the shard list no longer covers
        # whatever shard they live in.
        logger.warning(
            f"{len(missing)}/{len(data_filter_list)} filter UIDs are absent from the "
            f"{subset}/{split} shard index (e.g. {missing[:3]}) and will NOT be loaded "
            "while the shard list is restricted."
        )
    return sorted(shards)


def build_local_wds_pattern(data_split_path, modalities, shard_allowlist=None):
    """
    Build explicit shard list from actual local files.
    Returns a list of fully expanded shard URLs suitable for ResampledShards.

    `shard_allowlist` (list of ``shard-000NN.tar`` basenames) restricts the result to
    those shards; a shard in the allowlist that is missing locally is an error.
    """
    shard_sets = []

    for mod in modalities:
        mod_dir = os.path.join(data_split_path, mod)
        shards = sorted(glob.glob(os.path.join(mod_dir, "shard-*.tar")))
        if len(shards) == 0:
            raise RuntimeError(f"No shards found for modality {mod} in {mod_dir}")
        shard_sets.append(set(os.path.basename(s) for s in shards))

    # Only keep shard ids that exist for all modalities
    common_shards = sorted(set.intersection(*shard_sets))

    if shard_allowlist:
        wanted = set(shard_allowlist)
        absent = sorted(wanted - set(common_shards))
        if absent:
            raise RuntimeError(
                f"shards {absent} are in the allowlist but not present locally for every "
                f"modality under {data_split_path} — stage them first."
            )
        common_shards = [s for s in common_shards if s in wanted]

    # Reconstruct multi-modality pattern paths
    urls = [
        os.path.join(data_split_path, "[" + ",".join(modalities) + "]", shard)
        for shard in common_shards
    ]

    return urls


def cycle_shards(wds_data_pattern):
    # Already-expanded URL list (explicit shard allowlist) vs. a brace pattern to expand.
    url_list = (
        list(wds_data_pattern)
        if isinstance(wds_data_pattern, (list, tuple))
        else expand_source(wds_data_pattern, int(1e6))
    )

    for u in cycle(url_list):
        yield {"url": u}


def rename_modalities(sample, modality_paths):
    """
    Renames modalities to their corresponding names in modality_paths.
    """
    # Modality paths is a dictionary mapping "modality name" -> "path", where the path
    # is specified in the modality_info of the configuration file for each specific modality
    # TODO: Do we really need to specify the modality in the path or we can somehow tell them apart?
    return {out_path: sample[loaded_path] for out_path, loaded_path in modality_paths.items()}


def remove_extensions(sample):
    """
    In webdatasets, we identify the type of a given modality by adding an extension
    in the form f"{modality_name}.{modality_extension}", e.g. "rgb.jpg" or "caption.json".
    This function removes them and returns a dictionary of {f"{modality_name}": modality}.
    """
    return {remove_ext_with_gz(k): v for k, v in sample.items()}


def remove_ext_with_gz(s):
    if s.endswith(".gz"):
        s = s.replace(".gz", "")
    return os.path.splitext(s)[0]


def check_if_valid_tar(tar_url: str, key_filter=None):
    # Assumes local filesystem .tar (not .tar.gz). For remote/streaming,
    # fall back to wds.tarfile_samples.
    # Note: This function doesn't work with S3 URLs directly
    if tar_url.startswith("s3://") or tar_url.startswith("pipe:"):
        return True  # Skip validation for S3/pipe URLs
    with tarfile.open(tar_url, mode="r:") as tf:
        current_key = None
        keep = False
        for ti in tf:
            if not ti.isfile():
                continue
            base = os.path.basename(ti.name)
            # key is the filename stem before the first dot; matches WebDataset convention
            stem = base.split(".", 1)[0]
            if stem != current_key:
                current_key = stem
                keep = (key_filter is None) or current_key.split("/")[-1] in key_filter

                if keep:
                    return True

        return False


def multi_tarfile_samples(
    src_iter: Iterable[Dict[str, Any]],
    modality_name_map: Optional[Mapping[str, str]] = None,
    handler: Callable[[Exception], bool] = warn_and_continue,
    key_filter: Optional[list[str]] = None,
):
    """Webdataset does not support splitting up shards by modality, so we need to do this manually.
    Usually, we would need to save all modalities in the same tar file,
    e.g. shard_root_train/{00000..12345}.tar,
    where each shard contains 1000 samples and each sample contains all modalities.
    This is not flexible when adding new modalities, so we instead save each modality in
    a separate tar file, e.g. shard_root_train_rgb/{00000..12345}.tar,
    shard_root_train_caption/{00000..12345}.tar, etc., where each shard contains
    again 1000 samples, but each sample contains only one modality. All samples in all shards have
    to be aligned.

    This function takes an iterator over shard URLs, where we use brace expansion to specify
    multiple tar files per modality. E.g. shard_root_train_[rgb,caption]/00123.tar will be expanded
    to shard_root_train_rgb/00123.tar and shard_root_train_caption/00123.tar,
    and the samples from these two tar files will be combined into a single sample.

    Args:
        src_iter: Iterator over shards that *already brace expanded the shard numbers*,
            e.g. {'url': 'shard_root_train_[rgb,caption]/00000.tar'},
            {'url': 'shard_root_train_[rgb,caption]/00001.tar'}, ...
            This function will also work when no square braces for multiple modalities are used,
            e.g. {'url': 'shard_root_train/00000.tar'}, ...
            It can be a drop-in replacement for wds.tarfile_samples.
        modality_name_map: Optional dictionary specifying a mapping from modality folder names to
            arbitrary other names.
        handler: Function that handles exceptions. If it returns True, the shard is skipped.
            If it returns False, the function exits.

    Yields:
        Dictionary of aligned samples from all modalities.
    """
    set_key_filter = set(key_filter) if key_filter is not None else None

    for src in src_iter:

        # Multi tar file URLs use brace expansion with square braces
        multi_tar_urls = src["url"].translate(str.maketrans("[]", "{}"))
        modality_names = extract_modality_names(multi_tar_urls)
        if len(modality_names) == 0:
            # Case where multi-modal braceexpand is not used, e.g. shard_dir/shard00000.tar
            modality_names = [None]
            multi_tar_urls = [multi_tar_urls]
        elif len(modality_names) == 1:
            # Brace expand doesn't work with a single entry, e.g. shard_dir/[foo]/shard00000.tar
            multi_tar_urls = [multi_tar_urls.replace("{", "").replace("}", "")]
        else:
            # Remaining cases where multiple modalities are specified
            # e.g. shard_dir/[foo,bar]/shard00000.tar
            multi_tar_urls = list(braceexpand.braceexpand(multi_tar_urls))

        if set_key_filter is not None:
            # If we are filtering by keys, we need to check if the tar file is valid
            # and contains the keys we are looking for
            valid_tar = check_if_valid_tar(tar_url=multi_tar_urls[0], key_filter=set_key_filter)
            if not valid_tar:
                logger.debug(f"Tar file {multi_tar_urls[0]} does not contain any valid keys.")
                continue

        # TODO: this can probably be made more efficient by prefiltering
        # against the exact keys we want, but for now boto3-via-webdataset
        # handles s3:// URLs directly.
        tar_iters = [
            wds.tariterators.tarfile_samples([{"url": tar_url}])
            for tar_url in multi_tar_urls
        ]

        try:
            # Loop over these iterators in parallel and combine the tar files
            # from different modalities
            timing = None
            merged_dict = None
            for multi_tar_files in zip(*tar_iters):

                merged_key = multi_tar_files[0]["__key__"]

                # __key__ has the format "/<folder>/<uid>"
                uid = merged_key.split("/")[-1]  # Extract UID from the key
                if set_key_filter is not None and uid not in set_key_filter:
                    # Drain but skip this sample across all modalities
                    if timing is None:
                        timing = time.time_ns()
                        logger.debug("Beginning skipping")
                    continue

                if timing is not None:
                    # If we are skipping samples, we can also skip the timing
                    # to avoid unnecessary overhead
                    skip_time = time.time_ns() - timing
                    logger.debug(f"Found {uid} in {skip_time} ns, or {skip_time / 1e9} s")
                    timing = None

                merged_dict = {}
                merged_dict["__key__"] = multi_tar_files[0]["__key__"]
                merged_dict["__url__"] = src["url"]

                # --- NEW: pick a single idx for the special modalities "part_2d", "part_3d" inherently gets picked from part_2d as well ---
                part_modalities = ["part_2d_rgb", "part_3d_sdf"]
                part_index = None
                for part_modality in part_modalities:
                    part_index = (
                        modality_names.index(part_modality)
                        if part_modality in modality_names
                        else None
                    )
                    if part_index:
                        break

                max_idx = -1
                selected_idx = None
                if part_index:
                    modality_dict = multi_tar_files[part_index]
                    for key in modality_dict.keys():
                        m = re.match(r"^(\d+)\..*\.npy$", key)
                        if m:
                            max_idx = max(max_idx, int(m.group(1)))
                    if max_idx >= 0:
                        selected_idx = np.random.randint(0, max_idx + 1)

                assert len(modality_names) == len(multi_tar_files)
                for modality_name, modality_dict in zip(modality_names, multi_tar_files):
                    _key = modality_dict.pop("__key__")
                    modality_dict.pop("__url__")

                    if _key != merged_dict["__key__"]:
                        raise ValueError(
                            f"Divergence detected! Trying to merge keys {_key} of {modality_name} "
                            f"and {merged_dict['__key__']} of merged_dict with modalities "
                            f"{merged_dict.keys()}."
                        )

                    for k, v in modality_dict.items():
                        # Original code allows multimodal tars but we do not
                        # as a tar can have multiple values attached to one __key__
                        # Use the same part index for I/O data from part modalities
                        if modality_name in part_modalities:
                            if selected_idx is None:
                                continue
                            if k.startswith(f"{selected_idx}."):
                                assert modality_name is not None
                                mapped_name = (
                                    modality_name
                                    if modality_name_map is None
                                    else modality_name_map.get(modality_name, modality_name)
                                )
                                # remove the prefix "{selected_idx}." from k
                                k_suffix = k[len(f"{selected_idx}.") :]
                                merged_dict[f"{mapped_name}.{k_suffix}"] = v

                            continue  # Part handling done, go next!

                        assert modality_name is not None
                        mapped_name = (
                            modality_name
                            if modality_name_map is None
                            else modality_name_map.get(modality_name, modality_name)
                        )
                        merged_dict[f"{mapped_name}.{k}"] = v
                yield merged_dict

        except Exception as e:
            last_key = (
                merged_dict.get("__key__", "<no-key-yet>")
                if isinstance(merged_dict, dict)
                else "<no-key-yet>"
            )
            logger.warning(e)
            logger.warning(
                f"Exception occurred while processing shard {src['url']!r} "
                f"(last sample __key__={last_key!r})."
            )
            if handler(e):
                logger.warning("Skipping shard...")
                continue
            else:
                break


def wds_decoder(key, value):
    if key.endswith((".jpg", ".jpeg", ".png", ".jpx")):
        with Image.open(io.BytesIO(value)) as img:
            return img.copy()  # Convert + copy to avoid lazy loading
    elif key.endswith(".npy"):
        try:
            content = np.load(io.BytesIO(value), allow_pickle=False)
        except Exception as e:
            logger.warning(
                f"Failed to load {key} as numpy array with exception {e}, "
                "trying with allow_pickle=True"
            )
            content = np.load(io.BytesIO(value), allow_pickle=True)
        return content
    elif "output" in key:
        return int(value)

    # If not an image, use the basic handlers (.txt, .json, .pickle, .npz, ...)
    # See https://github.com/webdataset/webdataset/blob/main/webdataset/autodecode.py
    return None


def repeat_fn(src, n_repeats=5):
    """
    Repeat each sample n_repeats times.
    E.g. A B C ... repeated 3 times becomes A A A B B B C C C ...
    Depending on the downstream application, a shuffle should be added after this.
    """
    for sample in src:
        for _ in range(n_repeats):
            yield sample


def filter_metadata(
    sample, metadata=["__key__", "__url__", "file_name", "class_name", "class_idx"]
):
    """Filters out non-modality entries specified in metadata when loading tar
    files with webdatasets."""
    return {k: v for k, v in sample.items() if k not in metadata}


def tok_to_int64(sample):
    """Convert token arrays to the dtype expected by the embedding path.

    Accept both ``tok_*`` and ``<modality>.tokens`` keys.
    """
    return {
        k: v.astype("int64")
        if isinstance(v, np.ndarray) and ("tok_" in k or k.endswith(".tokens"))
        else v
        for k, v in sample.items()
    }


def identity(sample):
    """Identity function that does nothing."""
    return sample


def _keyless_map(data, f, handler=wds.filters.reraise_exception):
    """Map samples without adding __key__."""
    for sample in data:
        try:
            result = f(sample)
        except Exception as exn:
            if handler(exn):
                continue
            else:
                break
        if result is None:
            continue
        yield result


map = wds.filters.pipelinefilter(_keyless_map)


def _sample_context(sample):
    """Best-effort extraction of __key__ + __url__ for diagnostic logging."""
    if not isinstance(sample, dict):
        return "<not-dict>", "<not-dict>"
    return sample.get("__key__", "<unknown>"), sample.get("__url__", "<unknown>")


def _logging_map(data, f, handler=wds.filters.reraise_exception):
    """Like _keyless_map but logs the failing sample's __key__ + __url__ before
    handing the exception to `handler`. Used to surface which shard / sample
    triggered a warn_and_continue in the data pipeline."""
    f_name = getattr(f, "__name__", repr(f))
    for sample in data:
        try:
            result = f(sample)
        except Exception as exn:
            key, url = _sample_context(sample)
            logger.warning(
                f"Dataloader map[{f_name}] failed: "
                f"__key__={key!r} __url__={url!r} exception={exn!r}"
            )
            if handler(exn):
                continue
            else:
                break
        if result is None:
            continue
        yield result


logging_map = wds.filters.pipelinefilter(_logging_map)


def _logging_decode(data, *args, handler=wds.filters.reraise_exception, **kw):
    """Drop-in for wds.filters.decode that logs __key__ + __url__ on failure."""
    decoder = wds.autodecode.Decoder(list(args), **kw)
    for sample in data:
        try:
            decoded = decoder(sample)
        except Exception as exn:
            key, url = _sample_context(sample)
            logger.warning(
                f"Dataloader decode failed: "
                f"__key__={key!r} __url__={url!r} exception={exn!r}"
            )
            if handler(exn):
                continue
            else:
                break
        yield decoded


logging_decode = wds.filters.pipelinefilter(_logging_decode)


def extract_modality_names(s):
    # Regular expression pattern to match anything enclosed in '{' and '}', and comma separated
    pattern = r"\{([^}]*)\}"
    match = re.search(pattern, s)
    return match.group(1).split(",") if match else []


def _zero_like(x, key=None):
    if isinstance(x, dict):
        return {k: _zero_like(v, key=k) for k, v in x.items()}

    if isinstance(x, torch.Tensor):
        if key in ("input_mask", "target_mask"):
            return torch.ones_like(x, dtype=torch.bool)
        return torch.zeros_like(x)

    if isinstance(x, np.ndarray):
        if key in ("input_mask", "target_mask"):
            return torch.ones_like(torch.from_numpy(x), dtype=torch.bool)
        return torch.zeros_like(torch.from_numpy(x))

    if isinstance(x, (list, tuple)):
        return type(x)(_zero_like(x[0]) for _ in range(len(x))) if len(x) else type(x)()

    if isinstance(x, (int, float, bool, str, bytes)):
        return type(x)()

    return None


def _union_zero_template(dst, src):
    """Union dicts; for values use zero-like. If key exists in both and both dicts, recurse."""
    if not isinstance(src, dict):
        return _zero_like(src)
    if not isinstance(dst, dict):
        dst = {}
    out = dict(dst)
    for k, v in src.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _union_zero_template(out[k], v)
        else:
            out[k] = _zero_like(v, key=k)
    return out


class MixtureDataset(IterableDataset):
    def __init__(self, data_iters, weights, modality_info):
        self.orig_data_iters = data_iters
        self.data_iters = [iter(data_iter) for data_iter in data_iters]  # Create initial iterators
        self.sampling_probs = np.array(weights) / sum(weights)
        self.modality_info = modality_info

        samples = []
        for i in range(len(self.data_iters)):
            try:
                s = next(self.data_iters[i])  # peek 1
            except StopIteration:
                self.reset_iterator(i)
                s = next(self.data_iters[i])
            samples.append(s)
            self.reset_iterator(i)  # <-- reset so nothing is lost

        empty = {}
        for s in samples:
            empty = _union_zero_template(empty, s)
        self.empty_template = empty

    def reset_iterator(self, idx):
        """Reset the iterator when exhausted."""
        self.data_iters[idx] = iter(self.orig_data_iters[idx])

    def __iter__(self):
        while True:
            dataset_idx = np.random.choice(len(self.sampling_probs), p=self.sampling_probs)
            try:
                data = next(self.data_iters[dataset_idx])
            except StopIteration:  # If the iterator is exhausted
                self.reset_iterator(dataset_idx)  # Reset it
                data = next(self.data_iters[dataset_idx])

            for key in data:
                if key == "__key__":
                    continue
                for key2 in data[key]:
                    if isinstance(data[key][key2], np.ndarray):
                        data[key][key2] = torch.from_numpy(data[key][key2])
            mod_dict = copy.deepcopy(self.empty_template)
            assert isinstance(mod_dict, dict)
            mod_dict.update(data)
            yield mod_dict


def build_mixture_dataloader(
    data_iters,
    weights,
    modality_info,
    batch_size,
    num_workers,
    epoch_size,
    num_gpus,
    prefetch_factor=1,
):
    logger.info("building mixture dataloader")
    logger.info(f"number of data iterators: {len(data_iters)}")
    worker_multiplier = num_workers if num_workers else 1
    mixture_pipe = wds.pipeline.DataPipeline(
        MixtureDataset(data_iters, weights, modality_info),
        wds.filters.batched(batch_size, collation_fn=default_collate, partial=False),
    ).with_epoch(
        epoch_size // (num_gpus * worker_multiplier * batch_size)
    )  # Pre-define iterator length

    mixture_loader = wds.compat.WebLoader(
        mixture_pipe,
        num_workers=num_workers,
        batch_size=None,
        prefetch_factor=prefetch_factor if num_workers and num_workers > 0 else None,
        pin_memory=True if num_workers and num_workers > 0 else False,
        persistent_workers=True if num_workers and num_workers > 0 else False,
    )

    return mixture_loader
