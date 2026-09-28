# Data generation and pseudo-labelling

This stage turns a source object into the modalities used by OmniDiMM. A source object
normally consists of a mesh, a caption, and optional metadata. The mesh provides geometry,
appearance, and camera-aware observations while text and metadata provide the 1D descriptions. Together
they cover the 1D, 2D, and 3D modalities used by the model.

The repository-level [`data_generation.py`](data_generation.py) command creates the shared raw
bundle: rendered passes, camera poses, and a manifest. It can also write the data-only input for
any individual modality, or for the complete modality set.

## Modalities produced from the source

The table below is the complete set of modalities that can be prepared from a mesh,
caption, and, where available, object metadata. The entries describe the semantic dimensionality
of a modality, not necessarily the file format used to store its labels.

| Modality | Dimensionality | Source and pseudo-label |
| --- | --- | --- |
| `marvel_text` | 1D | Caption plus optional MARVEL annotation fields retained at the text levels used by the model. |
| `metadata_text` | 1D | Object metadata and annotations supplied with the source record, serialized as text. |
| `palette` | 1D | A multi-level colour palette estimated from the mesh appearance and rendered views. |
| `t5_embedding` | 1D | An input-only T5 representation of a caption or other supplied text. |
| `raw_rgb_448` | 2D | A raw RGB camera view retained at the model input resolution. |
| `image_cosmos` | 2D | An RGB render in the image convention used by the view codec. |
| `image_cosmos_448` | 2D | A higher-resolution RGB render in the image convention used by the view codec. |
| `depth_cosmos` | 2D | A depth pass from the renderer, aligned with the RGB camera. |
| `normals_v2@224` | 2D | A surface-normal pass from the renderer, aligned with the RGB camera. |
| `mask` | 2D | The foreground mask obtained from the rendered alpha pass. |
| `canny_edges` | 2D | Canny edges computed from the RGB view. |
| `CLIP-B16-224` | 2D | A dense CLIP feature map computed from the RGB view, before the OmniDiMM codec. |
| `DINOv2-B14-224` | 2D | A dense DINOv2 feature map computed from the RGB view, before the OmniDiMM codec. |
| `DINOv2-B14-global` | 2D | A global DINOv2 feature computed from the RGB view, before the OmniDiMM codec. |
| `mesh_cube3d` | 3D | Surface points and normals sampled from the source mesh. |
| `voxel_grid_3dvqvae` | 3D | A voxelisation of the source mesh. |
| `bbox` | 3D | The normalized bounds of the source mesh, stored as a structured text representation. |
| `sdf_64` | 3D | An unsigned distance field computed from the source geometry. |
| `trellis` | 3D | Sparse TRELLIS features and coordinates derived from the mesh and posed views. |
| `triplane` | 3D | The ordered posed RGB views and cameras used by the LRM to predict triplanes. |
| `nerf_outputs` | 3D | The ordered posed RGB views and cameras used to obtain the colour-and-density grid. |
| `ulip` | 3D | A global ULIP feature computed from a point cloud sampled from the mesh. |
| `partfield` | 3D | Object-part features computed from the source mesh. |

The mesh is the source for geometry, rendered appearance, depth, normals, masks, palettes, boxes,
fields, and whole-object features. A caption supplies the text and T5 modalities, while metadata
modalities use the optional JSON passed with `--metadata-file`. The per-view modalities share the
same camera poses, so an image feature, depth map, normal map, and mask remain paired with the RGB
view from which they were derived.

## The shared raw bundle

The staged entry point is [`data_generation.py`](data_generation.py). With no modality flag it
keeps the lightweight behaviour and writes only the shared render bundle:

~~~bash
python data_generation.py \
  --mesh /path/to/object.glb \
  --out /path/to/raw/object \
  --uid object_uid \
  --folder objaverse \
  --caption 'a short object caption' \
  --n-views 20 \
  --seed 0
~~~

The output directory must be empty. A normal run contains the shared render set and one manifest:

~~~text
raw/object/
├── raw_data.json
├── transforms_all.json
├── rgb/
├── depth/
├── normals/
└── alpha/
~~~

To prepare one or more modality inputs in the same run, list them explicitly:

~~~bash
python data_generation.py \
  --mesh /path/to/object.glb \
  --out /path/to/raw/object \
  --caption 'a short object caption' \
  --modalities image_cosmos DINOv2-B14-224 sdf_64 mesh_cube3d
~~~

`--all-modalities` will give you a complete modality set for the input object(s). It also runs the
external feature, TRELLIS, T5, and LRM preprocessing needed by those inputs, so those assets must
be installed on the machine doing data preparation.

`raw_data.json` is the hand-off file. It contains the stable object key, the source mesh, the
caption, the camera field of view, and one transform matrix plus relative paths for every view.
The paths are relative to the object directory, so the directory can be copied or cached as a
single unit. The renderer may also write `transforms_all.json` with the camera information it used.

The command directly renders four base passes:

- RGB, which is the source for raw RGB, image, edge, CLIP, and DINO modalities.
- Depth, which is the source for the depth modality.
- Surface normals, which are the source for the normal modality.
- Alpha, which is converted into the foreground mask.

When selected, each remaining entry is written below `modalities/<name>/` and referenced by
`raw_data.json` under `raw_modalities`. Geometry and field entries are `.npz` payloads, image
entries are per-view images, and CLIP/DINO entries are per-view feature maps. Text and T5 entries
already use the field names consumed by the shard builder. `triplane` and `nerf_outputs` retain the
posed image source because their LRM is part of the later modality-tokenization path.

If the input is intended to provide images only, pass `--rgb-only`.

## Camera sampling

The default sampler is reproducible random sampling. Set `--seed` when the view set needs to be
recreated. Use `--cam-sample-mode uniform` for a regular camera grid:

~~~bash
python data_generation.py \
  --mesh /path/to/object.glb \
  --out /path/to/raw/object \
  --n-views 20 \
  --cam-sample-mode uniform
~~~

The camera matrices in `raw_data.json` must stay paired with their images. Re-rendering the same
object with a different camera set is a new labelled example, even if the object UID is the same.

## Rendering requirements

Depth, normal, and alpha passes use the Blender renderer configured for the data labelling
scripts. Set the renderer explicitly when more than one Blender installation is available:

~~~bash
export OMNIDIMM_BLENDER_RENDER_BIN=/path/to/blender-4.0.2/blender
python data_generation.py \
  --mesh /path/to/object.glb \
  --out /path/to/raw/object
~~~

Keep the resolution consistent within a collection. A changed resolution changes the pixel
labels and must be reflected in the downstream preprocessing settings.

## Checks before hand-off

For each object, check the following before moving on:

1. `raw_data.json` exists and its `key` is the intended `folder/uid`.
2. Every listed view has an RGB image and, unless `--rgb-only` was used, depth, normals, and
   alpha.
3. The transform matrices and field of view came from the same render run as the images.
4. Relative paths in the manifest still resolve after the directory is moved.
5. The caption and metadata attached to the object are the values intended for training.
6. Mesh-derived labels and whole-object features refer to the same source mesh as the render set.

If a modality is listed under `raw_modalities`, `tokenization.py` reads that payload instead of
re-rendering or re-labelling the mesh. A missing modality falls back to the older manifest-only
behaviour, which keeps existing raw bundles usable.
