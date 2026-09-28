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
"""Train OmniDiMM from an aligned WebDataset."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from .utils.hydra import register_custom_resolvers


PRESET_CONFIGS = {
    "any2any_1B": "4m_config_any2any_1B",
    "trellis_ft_1B_pseudolabeled": "4m_config_trellis_ft_1B_pseudolabeled",
    "sr_ft_1B": "4m_config_sr_ft_1B",
}


def train_parser() -> argparse.ArgumentParser:
    """Create the command-line wrapper around the Hydra training config."""
    parser = argparse.ArgumentParser(
        prog="omnidimm-train",
        description=(
            "Train OmniDiMM from an aligned WebDataset. Extra Hydra overrides are accepted "
            "after the standard options, for example epochs=1 or model.dim=128."
        ),
    )
    parser.add_argument(
        "--config-name",
        default="4m_config_raw_all_modalities",
        help="Hydra config under omnidimm/conf (default: 4m_config_raw_all_modalities)",
    )
    parser.add_argument(
        "--preset",
        choices=tuple(PRESET_CONFIGS),
        help=(
            "training preset; selects the 1B any-to-any, Trellis, or "
            "super-resolution config"
        ),
    )
    parser.add_argument(
        "--dataset-root",
        "--webdataset",
        type=Path,
        help="dataset root produced by omnidimm-build-webdataset",
    )
    parser.add_argument(
        "--eval-dataset-root",
        type=Path,
        help="optional evaluation dataset; defaults to the training dataset when supplied",
    )
    parser.add_argument("--split", default="train", help="training split under the dataset root")
    parser.add_argument("--eval-split", default=None, help="evaluation split")
    parser.add_argument(
        "--cache",
        "--root",
        dest="cache",
        type=Path,
        default=None,
        help="asset/checkpoint cache, mapped to the Hydra root override",
    )
    parser.add_argument("--run-dir", type=Path, default=None, help="training run directory")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="start from randomly initialized model weights",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        help=(
            "optional checkpoint to initialize from; enables start_from_existing so only "
            "weights are loaded and the preset schedule starts fresh"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="compose the selected Hydra configuration without instantiating the trainer",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Compose the selected config and run the trainer."""
    parser = train_parser()
    args, hydra_overrides = parser.parse_known_args(argv)
    if args.checkpoint is not None and args.no_pretrained:
        parser.error("--checkpoint and --no-pretrained are mutually exclusive")
    overrides = list(hydra_overrides)

    if args.cache is not None:
        overrides.append(f"root={args.cache}")
    if args.run_dir is not None:
        overrides.append(f"run_dir={args.run_dir}")
    if args.dataset_root is not None:
        overrides.extend(
            [
                f"train_dataloader.multimodal_dataset_root={args.dataset_root}",
                f"train_dataloader.split={args.split}",
            ]
        )
        evaluation_root = args.eval_dataset_root or args.dataset_root
        evaluation_split = args.eval_split or args.split
        overrides.extend(
            [
                f"test_dataloader.multimodal_dataset_root={evaluation_root}",
                f"test_dataloader.split={evaluation_split}",
            ]
        )
    elif args.eval_dataset_root is not None:
        overrides.extend(
            [
                f"test_dataloader.multimodal_dataset_root={args.eval_dataset_root}",
                f"test_dataloader.split={args.eval_split or args.split}",
            ]
        )
    if args.no_pretrained:
        overrides.append("load_pretrained=false")
    if args.checkpoint is not None:
        overrides.extend(
            [
                f"pretrained_model_path={args.checkpoint}",
                "load_pretrained=true",
                "start_from_existing=true",
            ]
        )

    config_name = PRESET_CONFIGS[args.preset] if args.preset is not None else args.config_name

    register_custom_resolvers()
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    config_dir = Path(__file__).resolve().parent / "conf"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg: DictConfig = compose(config_name=config_name, overrides=overrides)
        if args.dry_run:
            print(f"config={config_name}")
            print(f"root={cfg.root}")
            print(f"run_dir={cfg.run_dir}")
            print(f"train_dataset={cfg.train_dataloader.multimodal_dataset_root}")
            print(f"train_split={cfg.train_dataloader.split}")
            return
        trainer = instantiate(cfg.trainer, cfg=cfg)
        trainer.prepare_train()
        trainer.train()


__all__ = ["PRESET_CONFIGS", "main", "train_parser"]


if __name__ == "__main__":
    main()
