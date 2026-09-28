# **OmniDiMM**: Bridging 1D, 2D, and 3D with Any-to-Any Multimodal Modeling

 *Official implementation of **OmniDiMM**, an **Om**ni-**Di**mensional **M**ultimodal Foundation **M**odel capable of any-to-any modelling across a diverse set of 1D, 2D and 3D modalities.*

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://storage.googleapis.com/omnidimm-website/assets/OmniDiMM_ArXiv_Release.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-1f72b8.svg)](https://omnidimm.epfl.ch)
[![🤗 Hugging Face Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo-blue.svg)](https://huggingface.co/spaces/EPFL-VILAB/OmniDiMM)
[![🤗 Hugging Face Collection](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-blue.svg)](https://huggingface.co/collections/EPFL-VILAB/omnidimm)
[![Dataset](https://img.shields.io/badge/Dataset-Download-6f42c1.svg)](https://omnidimm.epfl.ch/?dataset=1)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

> **NeurIPS 2026**
>
> Jason Toskov<sup>1*</sup>, Oriol Barbany<sup>2*</sup>, Rishubh Singh<sup>1*</sup>, Jinya Sakurai<sup>1</sup>, Efe Tarhan<sup>1</sup>, Oğuzhan Fatih Kar<sup>4</sup>, Roman Bachmann<sup>4</sup>, Amir Zadeh<sup>3</sup>, Jesse Allardice<sup>4</sup>, Chuan Li<sup>3</sup>, Carme Torras<sup>2</sup>, Afshin Dehghan<sup>4</sup>, Amir Zamir<sup>1</sup>
>
> <sup>1</sup>Swiss Federal Institute of Technology (EPFL), <sup>2</sup>Institut de Robòtica i Informàtica Industrial, CSIC–UPC, <sup>3</sup>Lambda AI, <sup>4</sup>Apple
> <br><sub>\*equal contribution</sub>

![OmniDiMM pull figure](assets/figures/pull_small.svg)

 Our method enables any-to-any prediction across:

- 1D: Captions, Metadata, Color palettes
- 2D: RGB, Depth, Surface normals, Edges, Masks and Feature maps from DINOv2 and CLIP
- 3D: Meshes, Gaussian splats, NeRFs, Voxels, UDFs, Bounding boxes and 3D Part features

This any-to-any prediction is enabled by a suite of novel tokenizers we delevop for 3D modalities, which enable masked modeling of 3D modalities in the same space as existing 1D and 2D modalities.

Our model is capable of a vast range of tasks out of the box beyond just the standard tasks of 3D generation from images. mniDiMM can perform generation steered by coarse input modalities, decompose objects into parts, retrieve views and objects and much more without any additional training.

In this repo we release the code needed to **generate data** from meshes, use our **trained tokenizers** to tokenize data, **train OmniDiMM** with new data and **run generation** with our trained models.

## Table of Contents

- [**OmniDiMM**: Bridging 1D, 2D, and 3D with Any-to-Any Multimodal Modeling](#omnidimm-bridging-1d-2d-and-3d-with-any-to-any-multimodal-modeling)
  - [Table of Contents](#table-of-contents)
  - [Setup](#setup)
    - [Package Installation](#package-installation)
    - [Extra requirements](#extra-requirements)
    - [Pre-downloading](#pre-downloading)
  - [Quickstart](#quickstart)
  - [Data](#data)
    - [Modalities](#modalities)
    - [Data Preparation](#data-preparation)
  - [Tokenization](#tokenization)
  - [Model training](#model-training)
  - [Generation](#generation)
    - [Generation preparation](#generation-preparation)
    - [Defining and running a generation chain](#defining-and-running-a-generation-chain)
    - [Conditioning options](#conditioning-options)
    - [Feature modalities](#feature-modalities)
    - [Generation samples](#generation-samples)
  - [Citation](#citation)
  - [License](#license)

## Setup

Running the model needs one CUDA GPU. We ran it on a single H100, which was sufficient.

### Package Installation

First clone the repo:

```bash
git clone https://github.com/EPFL-VILAB/omnidimm
cd omnidimm
```

The recommended method of working with OmniDiMM is to use the provided Dockerfile:

```bash
docker build -t omnidimm .
docker run --gpus all -it -v "${OMNIDIMM_CACHE:-$HOME/.cache/omnidimm}:/cache" \
  -e OMNIDIMM_CACHE=/cache omnidimm
```

Then install the package itself:

```bash
pip install -e . --no-deps
```

You can also install with pip instead if you have python 3.10 and cuda 12.4 available. Make sure that `git` and `nvcc` are on PATH before running:

```bash
python3.10 -m venv ~/omnidimm-venv
source ~/omnidimm-venv/bin/activate
cd omnidimm
bash scripts/install_pip.sh                        # core + 21 codecs
INCLUDE_TRELLIS=true bash scripts/install_pip.sh   # + the splat stack
INCLUDE_FAISS=true  bash scripts/install_pip.sh    # + retrieval
INCLUDE_TRELLIS=true INCLUDE_FAISS=true bash scripts/install_pip.sh # + everything
```

### Extra requirements

Blender needs to be installed for data labelling (to render 2D modalities from meshes) and for
visualizing the generated 3D modalities. These both need different blender versions,
so in general you should install both.

```bash
python scripts/install_blender_labelling.py                    # 4.0.2 - labelling renderer
python scripts/install_blender_labelling.py --version 5.1.1    # 5.1.1 - visualisation scenes
export OMNIDIMM_BLENDER_RENDER_BIN=/tmp/blender-4.0.2-linux-x64/blender
export OMNIDIMM_BLENDER_BIN=/tmp/blender-5.1.1-linux-x64/blender
```

If you want to generate new 3DGS data, you will need extra installs for trellis:

```bash
bash scripts/install_trellis_upstream.sh
```

### Pre-downloading

```bash
export OMNIDIMM_CACHE="${OMNIDIMM_CACHE:-$HOME/.cache/omnidimm}"

python scripts/prefetch.py --dry-run    # sizes and destinations, downloads nothing
python scripts/prefetch.py              # checkpoints + tokenizers + one shard + the demo mesh
python scripts/prefetch.py --all        # also Blender, Cap3D and MARVEL-40M
python scripts/prefetch.py --what tokenizers
```

There are some heavy files needed to run generation which will download when ran for the first time.
To speed the first run up, you can dowload all these files ahead of actually using the model:

| group | size | from |
| --- | --- | --- |
| `checkpoints` | 15.2 GB | `EPFL-VILAB/OmniDiMM-model` a2a 7.6 GB, SR 7.6 GB, text tokenizer |
| `tokenizers` | 31.9 GB | the tokenizer suite |
| `shard` | ~2 GB | `datasets.epfl.ch/vilab`, one test shard, 7 modalities |
| `mesh` | ~10 MB | Objaverse, the demo object |
| `blender` | ~700 MB | both versions |
| `captions` | 3.7 GB | Cap3D (130 MB) + MARVEL-40M (3.6 GB), for `marvel_text` only |

## Quickstart

We provide jupyter notebooks with pre-existing examples of OmniDiMM operating.

For a complete example of a generation task being completed, try looking through and running `notebooks/generation_from_raw_inputs.ipynb`

If you've chosen not to pre-download files during the installation, necessary files will be downloaded on demand as the notebook runs.

The repository-level entry points are:

| File | Installed command | Purpose |
| --- | --- | --- |
| [`data_generation.py`](data_generation.py) | `omnidimm-generate-data` | Prepare reusable raw inputs for selected modalities |
| [`tokenization.py`](tokenization.py) | `omnidimm-tokenize` | Load one modality tokenizer and encode labelled data |
| [`build_webdataset.py`](build_webdataset.py) | `omnidimm-build-webdataset` | Pack token samples into aligned WebDataset shards, or build directly from meshes |
| [`train.py`](train.py) | `omnidimm-train` | Compose a Hydra training run and launch the trainer |
| [`generation.py`](generation.py) | `omnidimm-generate` | Run the command-line generation tasks |

The installed `omnidimm-*` commands point to these same files. The Python files are useful when
running from a checkout, while the commands are convenient after installation.

## Data

### Modalities

Our model ships compatible with over 20 modalities:

Modality | Dimensionality | Description
--- | --- | ---
`marvel_text` | 1D | Multi-level object captions
`metadata_text` | 1D | Multi-type metadata in text form
`palette` | 1D | Multi-level object colour palette
`raw_rgb_448` | 2D | Raw non-tokenized RGB image inputs
`t5_embedding` | 1D | Input-only T5 hidden-state embeddings from arbitrary captions
`image_cosmos` | 2D | RGB images
`image_cosmos_448` | 2D | High-resolution RGB images
`depth_cosmos` | 2D | Depth maps
`normals_v2@224` | 2D | Surface normals
`mask` | 2D | Object vs background masks
`canny_edges` | 2D | Canny edges
`CLIP-B16-224` | 2D | Dense CLIP feature maps
`DINOv2-B14-224` | 2D | Dense DINOv2 feature maps
`DINOv2-B14-global` | 2D | Global DINOv2 features
`mesh_cube3d` | 3D | Mesh geometries
`voxel_grid_3dvqvae` | 3D | Voxel grids
`bbox` | 3D | 3D bounding boxes
`sdf_64` | 3D | Unsigned distance fields
`trellis` | 3D | 3D Gaussian splats
`triplane` | 3D | NeRF weights
`nerf_outputs` | 3D | RGB/density 3D grids
`ulip` | 3D | ULIP-2 global features
`partfield` | 3D | Object part features

### Data Preparation

For the render and pseudo-labelling workflow, see [README_DATA.md](README_DATA.md).

Given a `.glb` mesh and a caption, all modalities can be prepared with our pipeline: geometry and
renders come from the mesh, and text-like modalities come from supplied annotations. 2D
modalities require Blender to enable rendering and some modalities generate faster if a GPU is
available to enable model inference on an accelerator. Examples of data preparation for all
modalities are in `notebooks/mesh_pseudolabelling_and_tokenization.ipynb`.

For example, to generate every raw modality for an object you can run:

```bash
python data_generation.py \
  --mesh /path/to/object.glb \
  --out /path/to/raw/object \
  --caption "an object" \
  --all-modalities
```

Without `--all-modalities`, the same command writes only the shared render bundle. Use
`--modalities image_cosmos sdf_64` to prepare a selected subset.

## Tokenization

The detailed tokenizer and asset-loading guide is in [README_TOKENIZATION.md](README_TOKENIZATION.md).

Tokenization takes the modalities that have been generated by the data-processing pipeline, and converts them into discrete tokens with a modality-specific tokenizer. The required external files are pulled from GitHub and Hugging Face when available.

For example, to encode a mesh representation into tokens:

```bash
python tokenization.py \
  --modality mesh_cube3d \
  --input /path/to/raw/object/raw_data.json \
  --out /path/to/token-samples/object-mesh
```

To build a WebDataset from those token samples to use for training an OmniDiMM model, run:

```bash
python build_webdataset.py \
  --samples-root /path/to/token-samples \
  --out /path/to/omnidimm_dataset
```

To generate a WebDataset directly from a set of objects, you can use `omnidimm-build-webdataset` (or similarly `build_webdataset.py`).

A full training-compatible dataset can be build from either a set of objaverse IDs or directly from mesh `.glb` files. For example you can build a small test dataset of samples that are required to have captions and metadata available over some modalities:

```bash
python build_webdataset.py \
  --out /path/to/omnidimm_known10_shards \
  --cache "$OMNIDIMM_CACHE" \
  --uids-file scripts/known_text_metadata_uids.txt \
  --count 10 \
  --split test \
  --require-metadata \
  --modalities marvel_text image_cosmos trellis \
  --n-views 20 \
  --shard-maxcount 10
```

`--require-metadata` keeps only objects with the requested annotation row, and `--modalities`
selects the outputs to write. If `--modalities` is omitted, the builder uses the full configured
set.

## Model training

For the training configuration tree, presets, distributed launch, and checkpoint layout, see [README_TRAINING.md](README_TRAINING.md).

You can then train OmniDiMM from the resulting WebDataset if you have one or more GPUs available:

```bash
torchrun --standalone --nproc_per_node=1 train.py \
  --preset any2any_1B \
  --dataset-root /path/to/omnidimm_known10_shards \
  --cache "$OMNIDIMM_CACHE" \
  --run-dir /path/to/omnidimm_train_any2any
```

There are three preset configurations available:

```bash
--preset any2any_1B # Any to any model training
--preset sr_ft_1B # RGB generation specialist
--preset trellis_ft_1B_pseudolabeled # 3DGS generation specialist
```

But you can create your own custom configurations if you want a different training setting.

## Generation

The generation API and its model, conditioning, camera, chain, and export interfaces are described in [README_GENERATION.md](README_GENERATION.md).

You can directly generate from a caption if desired:

```bash
python generation.py caption \
  --model-pth /path/to/a2a_checkpoint.pth \
  --root "$OMNIDIMM_CACHE" \
  --out /path/to/generation \
  --text "an object"
```

### Generation preparation

To perform more fine-grained generation, you construct a model `Suite`, which defines the set of models that can be used for generation, and a `Condition`, which defines the inputs used for generation.

```python
from omnidimm import assets
from omnidimm.core.address import Addr
from omnidimm.data import labelling
from omnidimm.generation.suite import ModelSuite

cache = assets.cache_dir()              # $OMNIDIMM_CACHE, else ~/.cache/omnidimm
checkpoints = assets.checkpoints(cache) # {"a2a": ..., "sr": ..., "text": ...}
assets.tokenizers(cache)                # the per-modality codecs

suite = ModelSuite.load(
  {"a2a": checkpoints["a2a"], "sr": checkpoints["sr"]}, 
  default="a2a",
  run_dir=str(cache / "run"), root=str(cache),
  training_config="a2a_1B"
)
labelling.register_all(suite.conditions)

condition = suite.conditions.from_raw("object.glb", Addr("mesh_cube3d"))
```

### Defining and running a generation chain

You can do generation of any *modality* or any *view* over any *steps*.

To define the views to generate, you construct a `Cameras` object such as a `Rig`, which defines a ring of cameras around an object at a fixed elevation:

```python
from omnidimm.generation.camera import Rig

rig = Rig(n_views=4, elevation=1.0)
```

One step is one generation pass per modality. As multiple views of a 2D modality are all considered the same modality, if you wish to generate full isolated views individually (rather than generating multiple views at the same time), you can split the generation of each view into a different step.

```python
from omnidimm.core.address import Addr
from omnidimm.generation import export as export_mod, tasks
from omnidimm.generation.camera import Rig
from omnidimm.generation.chain import run as chain_run
from omnidimm.generation.spec import ChainSpec, Drop, Step

spec = ChainSpec.of(
    # novel RGB views, one per step, so each sees the finished previous one
    *[Step.of(Addr("image_cosmos", view=v), model="a2a",
              params={"decoding_steps": 8, "temps": 0.0, "cfg_scales": 2.0})
      for v in range(1, 4)],
    # initial 448-pixel pass from a2a. these views are replaced by SR at the end
    *[Step.of(Addr.of("image_cosmos", view=v, level=448), model="a2a",
              params={"decoding_steps": 16, "temps": 0.0, "cfg_scales": 2.0})
      for v in range(1, 4)],
    # a whole ring in one step, so the row is consistent across views
    Step.of(*[Addr("depth_cosmos", view=v) for v in range(4)],
            params={"decoding_steps": 32, "temps": 0.0, "cfg_scales": 2.0}),
    # geometry
    Step.of(Addr("mesh_cube3d"), params={"decoding_steps": 16, "temps": 0.01, "cfg_scales": 2.0}),
    # a detailed caption, after the geometry
    Step.of(Addr.of("marvel_text", level=4),
            params={"decoding_steps": 24, "temps": 0.0, "cfg_scales": 2.0}),
    # terminal super-resolution pass, remove every a2a 448 view before regenerating them with SR
    Step.of(Addr.of("image_cosmos", view=1, level=448), model="sr",
            drop=Drop.of(*[Addr.of("image_cosmos", view=v, level=448) for v in range(1, 4)]),
            params={"decoding_steps": 16, "temps": 0.0, "cfg_scales": 2.0}),
    *[Step.of(Addr.of("image_cosmos", view=v, level=448), model="sr",
              params={"decoding_steps": 16, "temps": 0.0, "cfg_scales": 2.0})
      for v in range(2, 4)],
)

# Run the chain, detokenizing everything
result = chain_run.run(spec, suite, condition, cameras=rig, seed=0, detokenize=True)

# Make clean visualizations for all results
exported = export_mod.export(
  result,
  "out/gen",
  # Output types that are saved.
  # 'still' is blender renders, 'video' is trellis renderer videos
  # 'provenance' saves a description of the generation process
  # 'inputs' saves the conditioning data too.
  kinds=["png", "obj", "glb", "still", "video", "provenance", "inputs"],
  key="demo", 
  preview=tasks.previewer(suite)
)
```

### Conditioning options

If you are using a raw mesh input then `from_raw` will work fine, but there are other inputs that can be taken:

| constructor | for |
| --- | --- |
| `from_raw(source, addr, cameras=)` | Generate the modality defined by `addr` from `source` |
| `from_image(image, addr, cameras=, camera_angle_x=)` | A RGB picture |
| `from_image(image, Addr("raw_rgb_448"), cameras=PoseFree(...))` | An arbitrary RGB picture without a known camera; use [`omnidimm.pose`](omnidimm/pose) first for the full unposed-image path |
| `from_sample(sample, addrs, sources=)` | A real shard sample from a pregenerated WebDataset |
| `from_text(addr, prompt, raw=False)` | A text input |
| `from_palette(colors, addr=None)` | A hand-defined colour palette |
| `from_bbox(corners, addr=None)` | Six floats in [-1, 1] as a 3D box |
| `from_state(state, addrs=None)` | A finished chain's tokens, to seed another run or another model |

Multiple input conditions can be combined with `conditioning.combine()`:

```python
from omnidimm.generation.conditioning import combine

condition = combine(
    suite.conditions.from_raw("object.glb", Addr("mesh_cube3d")),
    suite.conditions.from_text(Addr("marvel_text"), "a red wooden chair"),
    suite.conditions.from_palette([(180, 30, 30), (235, 235, 235)]),
    suite.conditions.from_bbox((-0.5, -0.8, -0.4, 0.5, 0.8, 0.4)),
)
```

### Feature modalities

`ulip` and `DINOv2-B14-global` decode to a feature vector which can be used for retrieval. For this to work you need FAISS, and so make sure you have installed it with `INCLUDE_FAISS=true bash scripts/install_pip.sh`. Be aware that this will download an ~3GB index at runtime to match against.

### Generation samples

For examples of this generation in action you can check the provided jupyter notebooks:

- [generation_from_raw_inputs](notebooks/generation_from_raw_inputs.ipynb) for generating all modalities from a raw mesh.
- [generation_from_sharded_data](notebooks/generation_from_sharded_data.ipynb) for generating all modalities from sharded data.
- [local_demo](notebooks/local_demo.ipynb) for taking an arbitrary image through the full multimodal generation chain.

## Citation

```bibtex
@inproceedings{omnidimm2026,
  title={OmniDiMM: Bridging 1D, 2D, and 3D with Any-to-Any Multimodal Modeling},
  author={Toskov, Jason and Barbany, Oriol and Singh, Rishubh and Sakurai, Jinya and Tarhan, Efe and Kar, O\u{g}uzhan Fatih and Bachmann, Roman and Zadeh, Amir and Allardice, Jesse and Li, Chuan and Torras, Carme and Dehghan, Afshin and Zamir, Amir},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
}
```

## License

Code and model weights are released under the Apache 2.0 [LICENSE](LICENSE).
