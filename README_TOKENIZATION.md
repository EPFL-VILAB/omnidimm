# Tokenization

This stage consumes the labelled object sources produced by the data stage. It loads the configured
tokenizer for one modality, applies it to the labelled input, and writes a token-sample directory that
can be packed later. The same process covers the full 1D, 2D, and 3D vocabulary: text and feature
sequences, camera-aware image representations, and geometry or field representations. It does not
render meshes, choose objects, create pseudo-labels, or train the multimodal model.

## Input contract

Each object is described by the raw-data manifest and the files next to it. If data generation was
asked to prepare a modality, the manifest also contains a `raw_modalities` entry:

~~~text
raw/object/
├── raw_data.json
├── rgb/
├── depth/
├── normals/
└── alpha/
~~~

The optional entries are stored below `modalities/<name>/`. `tokenization.py` uses those files
first, so it does not render or pseudo-label the mesh a second time. Older manifests without
`raw_modalities` remain valid and use the original on-demand path.

The manifest supplies the stable key, the source mesh, camera matrices, field of view, and
relative paths to the render passes. Keeping those values together matters: view tokenizers need
the image and its camera, while LRM-style tokenizers need the complete ordered view set.

The complete list of model modalities and the source of each label is in
[README_DATA.md](README_DATA.md).

## Modality families

| Family | Examples | Typical input |
| --- | --- | --- |
| 1D | `marvel_text`, `metadata_text`, `palette`, `bbox`, `t5_embedding` | Caption, metadata, or a structured object summary. |
| 2D | `raw_rgb_448`, `image_cosmos`, `depth_cosmos`, `mask`, `canny_edges`, CLIP, DINOv2 | A rendered view and its camera-aligned passes. |
| 3D | `mesh_cube3d`, `voxel_grid_3dvqvae`, `sdf_64`, `triplane`, `nerf_outputs`, `trellis`, `ulip`, `partfield` | A generated `.npz` payload or an ordered posed-view source. |

All entries in the data-stage inventory are available as `--modality` choices. For text, palette, box, and T5
payloads already present in `raw_modalities`, the command copies the data into the token-sample
directory; the shard builder performs the final text packing where applicable.

## Loading a tokenizer directly

The public loader takes a modality name and returns the corresponding trained tokenizer:

~~~python
from pathlib import Path

from omnidimm.tokenizers.loader import load_modality_tokenizer

tokenizer = load_modality_tokenizer(
    'sdf_64',
    device='cuda',
    root=Path('/path/to/omnidimm_cache'),
)
tokens, centres = tokenizer.tokenize(model_input)
~~~

`model_input` is the preprocessed input expected by that modality. The loader handles the
modality configuration and checkpoint lookup; it does not invent a mesh, a camera, or a label.
Use the report command to see which assets are available in a cache:

~~~bash
python -m omnidimm.tokenizers.loader
~~~

Set `OMNIDIMM_ROOT` or pass `root=` explicitly. If an asset is fetched from Hugging Face, the
loader recognizes `OMNIDIMM_HF_TOKEN`, `HF_TOKEN`, and `HUGGING_FACE_HUB_TOKEN`. Large or
manually installed assets should be present in the cache before the first call.

## Tokenizing one labelled object

The repository-level command loads the standalone tokenizer stack and processes one modality at a
time. Its input is the manifest from the previous stage:

~~~bash
python tokenization.py \
  --modality mesh_cube3d \
  --input /path/to/raw/object/raw_data.json \
  --out /path/to/token-samples/object-mesh \
  --root /path/to/omnidimm_cache
~~~

For a view modality, choose the view explicitly. If that view was prepared already, the image or
feature map is loaded from the raw bundle:

~~~bash
python tokenization.py \
  --modality image_cosmos \
  --input /path/to/raw/object/raw_data.json \
  --view 3 \
  --out /path/to/token-samples/object-view-03 \
  --root /path/to/omnidimm_cache
~~~

3D and LRM-style modalities use a prepared `.npz` or posed source when one is present. Otherwise
they use the mesh and ordered views recorded in the manifest. For example:

~~~bash
python tokenization.py \
  --modality trellis \
  --input /path/to/raw/object/raw_data.json \
  --out /path/to/token-samples/object-trellis \
  --root /path/to/omnidimm_cache
~~~

Text and sequence modalities use the caption, metadata, or structured values associated with the
object. Supply `--caption` when the manifest has no caption:

~~~bash
python tokenization.py \
  --modality marvel_text \
  --input /path/to/raw/object/raw_data.json \
  --caption 'a short object caption' \
  --out /path/to/token-samples/object-text \
  --root /path/to/omnidimm_cache
~~~

Each invocation handles one modality. For whole-object modalities, repeating the command for the
same object produces separate modality samples that share one object key. View modalities are a
special case: `--view` selects one view for that invocation, but the current command does not
combine repeated invocations into a single multi-view sample. Do not make the view part of the
object key to work around this, since that would turn the views into separate training examples.

## What is written

Every output directory contains `sample.json` and the fields for one modality. The descriptor
points to files relative to itself:

| Result | Fields |
| --- | --- |
| Discrete 1D, 2D, or 3D tokens | `tokens.npy`, and `centers.npy` when the codec returns centres |
| Text or structured sequence | `text.json` |
| T5 input features | `data.npy` in float16 |
| Raw RGB input | `images.png` and `448_16.npy` |

For example:

~~~text
token-samples/object-mesh/
├── sample.json
├── tokens.npy
└── centers.npy
~~~

The descriptor has the stable key and the modality payload:

~~~json
{
  "format": "omnidimm-token-sample-v1",
  "key": "objaverse/object_uid",
  "modalities": {
    "mesh_cube3d": {
      "tokens.npy": "tokens.npy",
      "centers.npy": "centers.npy"
    }
  }
}
~~~

Centres are kept whenever the representation is spatial. Do not discard them: they are part of
the correspondence between a token sequence and the object or view that produced it.

## Passing samples on

Once the required modalities have been tokenized, the separate shard-building command can read
the sample descriptors:

~~~bash
python build_webdataset.py \
  --samples-root /path/to/token-samples \
  --out /path/to/omnidimm_dataset
~~~

The token-sample packer groups descriptors by their object key and accepts one payload for each
modality. It writes one tar stream per modality under `objaverse/<split>/` and expects those
streams to have the same object order. Use `--expected-keys-file` when missing objects should be
represented by zero-valued records with presence flags; without it, missing modality payloads are
simply absent.

This staged command is currently suitable for 1D modalities, whole-object 3D modalities, and a
single selected view. It is not yet the route for building a complete multi-view 2D training
dataset: a multiview payload must contain arrays shaped like
`tokens.npy = (views, tokens_per_view)` and `centers.npy = (views, tokens_per_view, dimensions)`,
but `tokenization.py --view N` writes only the selected view and the packer rejects a second
payload for the same modality and object key.

For a complete training dataset with multi-view 2D modalities, use the raw-mesh mode of the same
script for now. It renders one shared camera set, tokenizes every selected view, and writes the
stacked arrays before sharding:

~~~bash
python build_webdataset.py \
  --mesh-files /path/to/object.glb \
  --caption 'a short object caption' \
  --out /path/to/omnidimm_dataset \
  --modalities image_cosmos depth_cosmos normals_v2@224 mask canny_edges \
  --n-views 20
~~~

The raw-mesh path can also be selected with Objaverse IDs or a mesh manifest. It remains separate
from the data-only preparation path above: `data_generation.py` can already save every rendered
view and its camera metadata, but the staged tokenization path still needs an aggregation step
before those per-view outputs can be packed as one multiview sample.
