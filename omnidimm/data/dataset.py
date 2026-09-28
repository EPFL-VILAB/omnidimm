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
import gzip
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from functools import cached_property
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from warnings import warn

import orjson
from loguru import logger
from torch.utils.data import Dataset
from tqdm import tqdm

from ..utils.distributed import is_main_process


def oxl_file_identifier_to_file_path(file_identifier: str) -> str:
    """Convert an Objaverse-XL ``fileIdentifier`` URL to a path under the download root."""
    user, repo, _, _, *path_in_repo = file_identifier.split(os.path.sep)[3:]
    path = os.path.join("repos", user, repo, *path_in_repo)
    base_path, ext = os.path.splitext(path)
    if not ext and base_path.endswith(".glb"):
        # A file in Objaverse-XL is of the type /path/to/.glb
        return base_path
    return base_path + ".glb"


class LazyPathDict:
    def __init__(self, data: Dict, convert_key: bool = False, convert_value: bool = False):
        self.data = data
        self.convert_key = convert_key
        self.convert_value = convert_value

    def __getitem__(self, key):
        if self.convert_key:
            key = str(key)
        value = self.data[key]
        if self.convert_value:
            value = Path(value)
        return value

    def __len__(self):
        return len(self.data)

    def __contains__(self, key):
        if self.convert_key:
            key = str(key)
        return key in self.data


@dataclass()
class StandardDatasetMetadata:
    _uids: List[str]
    _paths: List[Path]
    _folder_set: set[str]
    _uid_to_path_str: Dict[str, str]
    _path_to_folder_uid_str: Dict[str, str]
    path_to_idx: Dict[Path, int]
    idx_to_path: Dict[int, Path]
    all_folders: List[str]
    uid_to_path: LazyPathDict
    path_to_folder_uid: LazyPathDict
    path_to_uid: LazyPathDict
    folder_uid_to_path: LazyPathDict
    uid_to_idx: Dict[str, int]
    idx_to_uid: Dict[int, str]


STANDARD_DATASET_METADATA: dict[str, StandardDatasetMetadata] = {}


@dataclass
class SpecificDataset(Dataset, ABC):
    """Abstract base class for specific datasets."""

    def __init__(
        self,
        root: Optional[os.PathLike],
        partition: str,
        dataset_name: Optional[str] = None,
        file_extension: Optional[str] = None,
        apply_augmentation: bool = False,
        use_metadata_global: bool = True,
        ds_key_postfix: str = "",
        debug: bool = False,
        **kwargs,
    ):
        super().__init__()

        global STANDARD_DATASET_METADATA

        self.root = root
        self.dataset_name = dataset_name
        self.file_extension = file_extension
        self.apply_augmentation = apply_augmentation
        self.partition = partition
        self.debug = debug
        self.use_metadata_global = use_metadata_global
        self.ds_key_postfix = ds_key_postfix

        if self.apply_augmentation and partition != "train":
            warn(f"Applying augmentation to {partition} partition. Is this desired?")

        if root is None:
            logger.warning("No root directory provided. Dataset will be empty.")
            return

        self.ds_key = f"{dataset_name}_{partition}_" + "_".join(self.ds_key_postfix)

        if self.use_metadata_global and getattr(self, "ds_key", None) in STANDARD_DATASET_METADATA:
            # Unpack metadata into instance variables
            metadata = STANDARD_DATASET_METADATA[self.ds_key]
            for field in fields(metadata):
                setattr(self, field.name, getattr(metadata, field.name))

            logger.info(f"Using global metadata for SpecificDataset with key {self.ds_key}.")
        else:
            # We assume that the key private variables are not set and need to be set in subclasses
            self._uids = self._build_uids()
            self._paths = self._build_paths()

            if self.debug:
                all_samples = len(self._paths)
                self._paths = self._paths[:30000]
                logger.info(
                    f"Debug mode enabled. Using only {len(self._paths):_} samples "
                    f"among {all_samples:_}."
                )

            self._folder_set = self._build_folder_set()
            self._uid_to_path_str = self._build_uid_to_path_str()
            self._path_to_folder_uid_str = self._build_path_to_folder_uid_str()

            # Then we can set the metadata in the global variable
            STANDARD_DATASET_METADATA[self.ds_key] = StandardDatasetMetadata(
                _uids=self._uids,
                _paths=self._paths,
                _folder_set=self._folder_set,
                _uid_to_path_str=self._uid_to_path_str,
                _path_to_folder_uid_str=self._path_to_folder_uid_str,
                path_to_idx=self.path_to_idx,
                idx_to_path=self.idx_to_path,
                all_folders=self.all_folders,
                uid_to_path=self.uid_to_path,
                path_to_folder_uid=self.path_to_folder_uid,
                path_to_uid=self.path_to_uid,
                folder_uid_to_path=self.folder_uid_to_path,
                uid_to_idx=self.uid_to_idx,  # type: ignore
                idx_to_uid=self.idx_to_uid,  # type: ignore
            )
            logger.info(f"Set global metadata for SpecificDataset with key {self.ds_key}.")

    @abstractmethod
    def _build_uids(self) -> List[str]:
        pass

    @abstractmethod
    def _build_paths(self) -> List[Path]:
        pass

    @abstractmethod
    def _build_folder_set(self) -> set[str]:
        pass

    @abstractmethod
    def _build_uid_to_path_str(self) -> Dict[str, str]:
        pass

    @abstractmethod
    def _build_path_to_folder_uid_str(self) -> Dict[str, str]:
        pass

    @cached_property
    def uids(self) -> List[str]:
        return self._uids

    @cached_property
    def paths(self) -> List[Path]:
        return self._paths

    @cached_property
    def folder_set(self) -> set[str]:
        return self._folder_set

    @cached_property
    def uid_to_path_str(self) -> Dict[str, str]:
        return self._uid_to_path_str

    @cached_property
    def path_to_folder_uid_str(self) -> Dict[str, str]:
        return self._path_to_folder_uid_str

    @cached_property
    def path_to_idx(self) -> Dict[Path, int]:
        return {path: idx for idx, path in enumerate(self.paths)}

    @cached_property
    def idx_to_path(self) -> Dict[int, Path]:
        return {v: k for k, v in self.path_to_idx.items()}

    @cached_property
    def all_folders(self) -> List[str]:
        return sorted(list(self.folder_set))

    @cached_property
    def uid_to_path(self) -> LazyPathDict:
        return LazyPathDict(data=self.uid_to_path_str, convert_value=True)

    @cached_property
    def path_to_folder_uid(self) -> LazyPathDict:
        return LazyPathDict(data=self.path_to_folder_uid_str, convert_key=True)

    @cached_property
    def path_to_uid(self) -> LazyPathDict:
        return LazyPathDict(data={v: k for k, v in self.uid_to_path.data.items()}, convert_key=True)

    @cached_property
    def folder_uid_to_path(self) -> LazyPathDict:
        return LazyPathDict(
            data={v: k for k, v in self.path_to_folder_uid.data.items()}, convert_value=True
        )

    @cached_property
    def uid_to_idx(self) -> Dict[str, int]:
        return {
            self.path_to_uid[path]: idx for path, idx in self.path_to_idx.items()  # type: ignore
        }

    @cached_property
    def idx_to_uid(self) -> Dict[int, str]:
        return {v: k for k, v in self.uid_to_idx.items()}

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Any:
        return self.paths[idx]

    def split_folder_uid(self, folder_uid: str):
        folder = folder_uid.split("/")[-2]
        uid = folder_uid.split("/")[-1]
        return folder, uid

    def augment(self, sample, **kwargs):
        raise NotImplementedError


class ObjaverseDataset(SpecificDataset):
    def __init__(
        self,
        files_per_folder: int = 5000,
        subset_path: Optional[str] = None,
        subsets: Optional[List[str]] = None,
        v1_dataset_path: Optional[str] = None,
        xl_dataset_path: Optional[str] = None,
        **kwargs,
    ):
        ds_key_postfix = "_".join(subsets) if subsets is not None else ""

        self.subset_path = subset_path
        self.subsets = subsets
        self.v1_dataset_path = v1_dataset_path
        self.xl_dataset_path = xl_dataset_path
        self.files_per_folder = files_per_folder

        super().__init__(ds_key_postfix=ds_key_postfix, **kwargs)

    def _build_uids(self):
        assert self.subsets is not None, "Subsets must be provided to build uids"
        uids = []
        for subset in self.subsets:
            uids.extend(uid for uid, _, _ in self._records(subset))
        return uids

    def _build_paths(self):
        assert self.root is not None, "Root directory must be set to build paths"
        assert self.subsets is not None, "Subsets must be provided to build paths"
        paths = []
        for subset in self.subsets:
            paths.extend(self._absolute(rel) for _, rel, _ in self._records(subset))
        return paths

    def _absolute(self, file_path: str) -> Path:
        """A record's path as the absolute one everything downstream compares against.

        Bundled lists are relative to the dataset root; a root-layout list is already absolute.
        """
        return Path(file_path) if os.path.isabs(file_path) else Path(os.path.join(self.root, file_path))

    def _records(self, subset: str) -> Sequence[Tuple[str, str, Optional[str]]]:
        """Return ``(uid, path, folder)`` records for a subset.

        Prefer an on-disk subset index when supplied; otherwise use the bundled index.
        """
        from .indices.object_index import objects, shipped_path

        on_disk = (
            Path(self.root or "") / self.subset_path / subset / f"{self.partition}.json"
            if self.subset_path is not None else None
        )
        if on_disk is not None and on_disk.is_file():
            return self.read_index(str(on_disk.parent), self.partition)
        if on_disk is not None and shipped_path(self.partition, subset) is None:
            # Neither source exists. `objects` raises next and names the bundled location; log the
            # on-disk one too, because hydra drops the path from the error it wraps.
            logger.error(f"no object list for {subset}/{self.partition} at {on_disk} either")
        return objects(self.partition, subset)

    def _build_folder_set(self):
        if not hasattr(self, "_folder_set"):
            self.index_dataset(self.v1_dataset_path, self.xl_dataset_path, self.files_per_folder)
        return self._folder_set

    def _build_uid_to_path_str(self):
        if not hasattr(self, "_uid_to_path_str"):
            self.index_dataset(self.v1_dataset_path, self.xl_dataset_path, self.files_per_folder)
        return self._uid_to_path_str

    def _build_path_to_folder_uid_str(self):
        if not hasattr(self, "_path_to_folder_uid_str"):
            self.index_dataset(self.v1_dataset_path, self.xl_dataset_path, self.files_per_folder)
        return self._path_to_folder_uid_str

    def read_index(self, path: str, partition: str) -> List[Tuple[str, str, None]]:
        """`(uid, path, None)` rows from a `<partition>.json` on disk, one JSON object per line."""
        with open(os.path.join(path, partition + ".json"), "r") as f:
            records = [orjson.loads(line) for line in f if line.strip()]
        return [(record["id"], record["file_path"], None) for record in records]

    def _maps_from_records(self) -> bool:
        """Build folder and path maps when indexed records include folder names."""
        assert self.subsets is not None
        folder_set: set[str] = set()
        uid_to_path: Dict[str, str] = {}
        path_to_folder_uid: Dict[str, str] = {}
        for subset in self.subsets:
            for uid, file_path, folder in self._records(subset):
                if folder is None:
                    return False
                path = str(self._absolute(file_path))
                uid_to_path[uid] = path
                path_to_folder_uid[path] = os.path.join(folder, uid)
                folder_set.add(folder)
        self._folder_set = folder_set
        self._uid_to_path_str = uid_to_path
        self._path_to_folder_uid_str = path_to_folder_uid
        logger.info(
            f"Indexed {len(uid_to_path):_} objects in {len(folder_set):_} folders from the bundled "
            f"object lists; no dataset scan needed."
        )
        return True


    def index_dataset(
        self,
        v1_dataset_path: Optional[str],
        xl_dataset_path: Optional[str] = None,
        files_per_folder: int = 5000,
    ):
        # Cache path
        assert self.root is not None, "Root directory must be set to index the dataset"
        # The bundled object lists already answer everything this scan produces, for exactly the
        # objects in the subset. Only a root-layout list (no `folder`) falls through to the dump.
        if self._maps_from_records():
            return
        ds_path = v1_dataset_path if xl_dataset_path is None else xl_dataset_path
        assert ds_path is not None, "Either v1_dataset_path or xl_dataset_path must be provided"
        index_file = os.path.join(self.root, f"{ds_path}_new_index.json.gz")

        # Check if the dataset has already been indexed
        if os.path.isfile(index_file):
            logger.info(f"Loading index from {index_file}...")
            with gzip.open(index_file, "r") as f:
                index = orjson.loads(f.read())

            self._folder_set = set(index["_folder_set"])
            self._uid_to_path_str = index["_uid_to_path_str"]
            self._path_to_folder_uid_str = index["_path_to_folder_uid_str"]

            logger.success(f"Loaded index from {index_file}")
            return

        logger.info(f"Indexing dataset at {index_file}...")

        # Index the dataset(s)
        max_folder_number = None

        self._folder_set = set()
        self.uid_to_path_base = {}
        self.path_to_folder_uid_base = {}

        assert v1_dataset_path is not None, "v1_dataset_path must be provided"
        with gzip.open(os.path.join(self.root, v1_dataset_path, "object-paths.json.gz"), "r") as f:
            object_paths = orjson.loads(f.read())
            for uid, val in tqdm(
                object_paths.items(),
                desc=f"Indexing {v1_dataset_path}",
                total=len(object_paths),
                disable=not is_main_process(),
            ):
                folder = val.split(os.path.sep)[1]
                path = Path(os.path.join(self.root, v1_dataset_path, val))
                self.uid_to_path_base[uid] = path
                self.path_to_folder_uid_base[path] = os.path.join(folder, uid)
                if xl_dataset_path is not None:
                    if max_folder_number is None:
                        # Initialize max_folder_number
                        max_folder_number = 0
                    max_folder_number = max(number_from_folder(folder), max_folder_number)
                self.folder_set.add(folder)

        if xl_dataset_path is not None:
            import objaverse.xl as oxl

            annotations = oxl.get_annotations(download_dir=os.path.join(self.root, xl_dataset_path))
            # Only github sources are supported
            annotations = annotations[annotations["source"] == "github"]
            uids = annotations["sha256"].values
            file_ids = annotations["fileIdentifier"].values

            for idx, (uid, file_id) in enumerate(
                tqdm(
                    zip(uids, file_ids),
                    desc=f"Indexing {xl_dataset_path}",
                    total=len(uids),
                    disable=not is_main_process(),
                )
            ):
                path = Path(
                    os.path.join(
                        self.root,
                        xl_dataset_path,
                        "github",
                        oxl_file_identifier_to_file_path(file_id),
                    )
                )
                self.uid_to_path_base[uid] = path
                assert max_folder_number is not None
                folder = folder_from_number(max_folder_number + 1 + idx // files_per_folder)
                self.path_to_folder_uid_base[path] = os.path.join(folder, uid)
                self._folder_set.add(folder)

        # Convert to savable types
        self._uid_to_path_str = {k: str(v) for k, v in self.uid_to_path_base.items()}
        self._path_to_folder_uid_str = {str(k): v for k, v in self.path_to_folder_uid_base.items()}

        # Save indexed dataset
        json_bytes = orjson.dumps({
            # JSON does not support sets, so convert to list
            "_folder_set": list(self._folder_set),
            "_uid_to_path_str": self._uid_to_path_str,
            "_path_to_folder_uid_str": self._path_to_folder_uid_str,
        })

        with gzip.open(index_file, "w") as f:
            f.write(json_bytes)

        logger.success(f"Created index and saved it to {index_file}")


class GSODataset(SpecificDataset):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def _build_uids(self):
        assert self.root is not None, "Root directory must be set to build uids"
        assert self.dataset_name is not None, "Dataset name must be set to build uids"
        uids = sorted(os.listdir(os.path.join(self.root, self.dataset_name)))
        return uids

    def _build_paths(self):
        # This is hardcoded to the format of the GSO dataset
        # TODO: we don't handle .obj files right now so this could come back to bite us?
        # An option is to just export everything as .glb through blender if there are e.g.
        # texturing issues
        assert self.root is not None, "Root directory must be set to build paths"
        assert self.dataset_name is not None, "Dataset name must be set to build paths"
        paths = [
            Path(os.path.join(self.root, self.dataset_name, f, "meshes", "model.obj"))
            for f in self.uids
        ]
        return paths

    def _build_folder_set(self):
        folder_set = set(["meshes"])
        return folder_set

    def _build_uid_to_path_str(self):
        uid_to_path_str = {uid: str(path) for uid, path in zip(self.uids, self.paths)}
        return uid_to_path_str

    def _build_path_to_folder_uid_str(self):
        self.path_to_folder_uid_base = {
            v: Path("meshes") / k for k, v in self.uid_to_path.data.items()
        }
        path_to_folder_uid_str = {str(k): str(v) for k, v in self.path_to_folder_uid_base.items()}
        return path_to_folder_uid_str


class OmniObject3DDataset(SpecificDataset):
    # Here we assume that the OmniObject3D models have been downloaded from the original source
    # and the tarfiles have been unzipped in the same directory and then removed.
    def __init__(self, **kwargs):
        self.classes_root = os.path.join(kwargs["root"], kwargs["dataset_name"], "raw", "raw_scans")
        self.classes = sorted(os.listdir(self.classes_root))
        super().__init__(**kwargs)

    def _build_uids(self):
        uids = []
        self.class_and_uids = []
        for cl in self.classes:
            class_uids = sorted(os.listdir(os.path.join(self.classes_root, cl)))
            uids.extend(class_uids)
            self.class_and_uids.extend([f"{cl}/{uid}" for uid in class_uids])

        return uids

    def _build_paths(self):
        # This is hardcoded to the format of the OmniObject3D dataset
        # TODO: we don't handle .obj files right now so this could come back to bite us?
        # An option is to just export everything as .glb through blender if there are e.g.
        # texturing issues
        paths = [
            Path(os.path.join(self.classes_root, cl_uid, "Scan", "Scan.obj"))
            for cl_uid in self.class_and_uids
        ]
        return paths

    def _build_folder_set(self):
        folder_set = set(["Scan"])
        return folder_set

    def _build_uid_to_path_str(self):
        uid_to_path_str = {uid: str(path) for uid, path in zip(self.uids, self.paths)}
        return uid_to_path_str

    def _build_path_to_folder_uid_str(self):
        self.path_to_folder_uid_base = {
            v: Path("Scan") / k for k, v in self.uid_to_path.data.items()
        }
        path_to_folder_uid_str = {str(k): str(v) for k, v in self.path_to_folder_uid_base.items()}
        return path_to_folder_uid_str


def folder_from_number(number: int):
    """Get string folder name from number.
    For example, 12568 -> "012-568", 56-> "000-056".

    Args:
        number: A number from 0 to 999_999.

    Returns:
        A string folder name in the format "000-000".
    """
    s = f"{number:06d}"  # Ensure at least 6 digits with zero-padding
    return f"{s[:-3]}-{s[-3:]}"  # Split into two parts


def number_from_folder(folder: str):
    """Get number from string folder name.
    For example, "012-568" -> 12568, "000-056" -> 56.

    Args:
        folder: A string folder name in the format "000-000".

    Returns:
        A number from 0 to 999_999.
    """
    return int(folder.replace("-", ""))  # Remove the dash
