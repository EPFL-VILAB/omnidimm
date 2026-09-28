# Model training

Training OmniDiMM is done with aligned WebDataset shards.
The shards may contain any combination of the 1D, 2D, and 3D modalities listed in
[README_DATA.md](README_DATA.md), including text sequences, image and feature views, geometry,
fields, and whole-object features. This stage controls configuration, distributed execution, masking,
optimization, and checkpointing. It does not render objects or load the tokenizer stack during a
normal training step.

## Input contract

The training loader expects one directory per modality below the dataset root:

~~~text
omnidimm_dataset/
└── objaverse/
    └── train/
        ├── marvel_text/
        │   └── shard-00000.tar
        ├── image_cosmos/
        │   └── shard-00000.tar
        ├── DINOv2-B14-224/
        │   └── shard-00000.tar
        ├── mesh_cube3d/
        │   └── shard-00000.tar
        └── ...
~~~

Every modality shard uses the same object keys. The composed configuration decides which
modalities are required, which can be absent, and how many views or tokens are read from each
sample. If the keys or modality names do not agree with the configuration, the failure should be
fixed in the dataset or configuration before starting a long run.

## Entry points and presets

To train you should use [`train.py`](train.py), also installed as `omnidimm-train`. It
selects a Hydra configuration and passes the remaining arguments through as Hydra overrides.
The package implementation is `omnidimm/train.py`.

The presets that can be used are:

| Preset | Configuration | Use |
| --- | --- | --- |
| `any2any_1B` | `4m_config_any2any_1B.yaml` | General any-to-any training |
| `sr_ft_1B` | `4m_config_sr_ft_1B.yaml` | Super-resolution fine-tuning |
| `trellis_ft_1B_pseudolabeled` | `4m_config_trellis_ft_1B_pseudolabeled.yaml` | TRELLIS-focused fine-tuning |

The default configuration is `4m_config_raw_all_modalities.yaml`. Use it when a named preset
does not describe the experiment. The preset controls the model size, modality vocabulary,
masking policy, optimizer, schedule, and initialization. Keep those choices in the config that
belongs to the run instead of copying values into a shell script.

## Compose a configuration first

`--dry-run` composes the selected configuration without constructing the trainer. This is the
quickest way to catch a wrong dataset path, split, preset, or Hydra override:

~~~bash
python train.py \
  --dry-run \
  --preset any2any_1B \
  --dataset-root /path/to/omnidimm_dataset \
  --cache /path/to/omnidimm_cache \
  --run-dir /path/to/omnidimm_run
~~~

The command prints the configuration name, asset root, run directory, and training dataset. Add
the same overrides that will be used for the real run, for example `epochs=1` or
`model.dim=128`, and inspect the composed configuration before submitting it.

## Start a run

Training is launched with `torchrun`. To train, run:

~~~bash
torchrun --standalone --nproc_per_node=8 train.py \
  --preset any2any_1B \
  --dataset-root /path/to/omnidimm_dataset \
  --cache /path/to/omnidimm_cache \
  --run-dir /path/to/omnidimm_run
~~~

For a one-GPU check:

~~~bash
torchrun --standalone --nproc_per_node=1 train.py \
  --preset any2any_1B \
  --dataset-root /path/to/omnidimm_dataset \
  --cache /path/to/omnidimm_cache \
  --run-dir /path/to/test_run \
  epochs=1
~~~

You should always train with `torchrun` or you will almost certainly run into errors.

## Dataset and evaluation overrides

`--dataset-root` maps to the training dataloader and, unless another path is provided, to the
evaluation dataloader as well. Use the split options when the shards use a different split:

~~~bash
torchrun --standalone --nproc_per_node=8 train.py \
  --preset any2any_1B \
  --dataset-root /path/to/train_and_eval \
  --split train \
  --eval-split validation \
  --cache /path/to/omnidimm_cache \
  --run-dir /path/to/omnidimm_run
~~~

`--eval-dataset-root` selects a separate evaluation dataset. Additional Hydra overrides are passed
after the standard options, so a run can change a single setting without maintaining another
near-duplicate YAML file.

## Starting from a checkpoint

Use `--no-pretrained` for a fresh model. Use `--checkpoint` to load weights from an existing run
while starting the selected preset's schedule:

~~~bash
torchrun --standalone --nproc_per_node=8 train.py \
  --preset sr_ft_1B \
  --checkpoint /path/to/a2a_run/checkpoints/last.pth \
  --dataset-root /path/to/omnidimm_dataset \
  --cache /path/to/omnidimm_cache \
  --run-dir /path/to/sr_run
~~~

`--checkpoint` and `--no-pretrained` are mutually exclusive. Keep the source configuration and
dataset manifest with the checkpoint; the model vocabulary and modality embeddings are part of the
checkpoint's assumptions.

## Run outputs

The run directory is separate from the dataset and asset cache. It contains the composed
configuration, logs, and checkpoint files. The trainer keeps `checkpoints/last.pth` for the latest
state and writes `checkpoints/best.pth` when validation improves.

Before a long run, validate the shard set with `scripts/validate_raw_shards.py` and keep its
report with the run configuration. If training fails while reading a batch, check the shard keys,
the configured modality names, and the selected split before changing model settings.

This document ends at the model checkpoint. Running a checkpoint to produce images, geometry, or
text is described separately in [README_GENERATION.md](README_GENERATION.md).
