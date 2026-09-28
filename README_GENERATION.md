# Generation

Generation starts with one or more trained checkpoints and a condition. It builds a chain of
model steps, samples the requested targets, and exports the result. A condition or target can be a
1D text or feature sequence, a 2D view or feature map, or a 3D geometry, field, or whole-object
representation.

Generation uses the same modality list as described in [README_DATA.md](README_DATA.md), but
the role of a modality changes with the task: text can describe an object, a view can anchor a
camera, and a 3D representation can provide geometry for subsequent image or feature generation.
Chains can mix these families, passing decoded outputs from one step into the next.

## The generation pieces

| Path | Purpose |
| --- | --- |
| `omnidimm/generation/suite.py` | Loads checkpoints and creates the shared inference context |
| `omnidimm/generation/conditioning/build.py` | Converts input sources into model conditions |
| `omnidimm/generation/chain/` | Runs an ordered sequence of sampling steps |
| `omnidimm/generation/spec.py` | Describes targets, models, and sampler settings |
| `omnidimm/generation/presets.py` | Provides the common generation chains |
| `omnidimm/generation/tasks.py` | Runs a task and writes exported artifacts |
| `omnidimm/generation/export/` | Writes images, geometry, text, videos, and provenance |

## Load a model suite

A suite can route different steps to different checkpoints. The names in the dictionary are
routing names, not model architectures:

~~~python
from omnidimm.generation.suite import ModelSuite

suite = ModelSuite.load(
    {
        'a2a': '/path/to/a2a_checkpoint.pth',
        'sr': '/path/to/sr_checkpoint.pth',
    },
    default='a2a',
    run_dir='/path/to/generation_run',
    root='/path/to/omnidimm_cache',
)
~~~

The suite creates the shared configuration and loads modality components lazily as a chain needs
them. The root must contain the runtime assets required by the selected inputs and outputs. Keep
the checkpoint paths, root, and run directory explicit when a result needs to be reproduced.

## Conditions

`Addr` identifies a modality and, for multiview modalities, a view or level:

~~~python
from omnidimm.core.address import Addr

rgb = Addr('raw_rgb_448', view=0)
cosmos = Addr.of('image_cosmos', view=0, level=448)
mesh = Addr('mesh_cube3d')
~~~

The condition builder accepts the common source types:

| Constructor | Input |
| --- | --- |
| `from_raw(source, addr)` | A mesh, image, text source, or registered 3D input |
| `from_image(image, addr, cameras=...)` | An image with optional camera metadata |
| `from_sample(sample, addrs, sources=...)` | Values already present in a dataset sample |
| `from_text(addr, prompt)` | A text condition |
| `from_palette(colors, addr=...)` | RGB triples for a palette condition |
| `from_bbox(corners, addr=...)` | Six normalized box coordinates |
| `from_state(state)` | A previously serialized condition |

For example, a raw mesh can be the starting condition for a geometry-to-view task:

~~~python
condition = suite.conditions.from_raw(
    '/path/to/object.glb',
    Addr('mesh_cube3d'),
)
~~~

Several conditions can be combined before the first model step. Conditions can also be
serialized and restored when a chain is split across processes.

## Unposed image input

An arbitrary image does not come with a camera pose or a training-shard record. The supported
image front end is [`omnidimm.pose`](omnidimm/pose): after the image has been segmented and
centred, it estimates the in-plane roll, canonical scale and translation, and the camera direction.
The resulting `Prediction` can then enter the ordinary generation chain in either of two ways:

- (recommended) use `prediction.conditioning()` with `image_cosmos` and `prediction.cameras(...)` when the input
  should carry the predicted camera;
- use the upright RGB image with `raw_rgb_448` and `PoseFree` when the input should remain unposed.

The released image demo in [`notebooks/local_demo.ipynb`](notebooks/local_demo.ipynb) shows segmentation, pose prediction,
both conditioning choices, and the subsequent multimodal chain without a shard or known camera, so is a good reference for this generation.

~~~python
from omnidimm.core.address import Addr
from omnidimm.generation.camera import PoseFree
from omnidimm.pose import ArbitraryImage
from omnidimm.pose.predict import rgb_on_white

# rgba is a centred, segmented (H, W, 4) uint8 foreground image.
front = ArbitraryImage.load('/path/to/omnidimm_cache', device=str(suite.device))
prediction = front.run(rgba, seed=0)

posed_condition = suite.conditions.from_raw(
    prediction.conditioning(),
    Addr('image_cosmos', view=0),
    cameras=prediction.cameras(n_views=5),
)

pose_free_condition = suite.conditions.from_raw(
    rgb_on_white(prediction.upright),
    Addr('raw_rgb_448', view=0),
    cameras=PoseFree(n_views=1),
)
~~~

`ArbitraryImage.load` loads the three pose-prediction checkpoints from the cache. Keep the
foreground preparation and the pose prediction together with the generated `run.json`, since they
are part of the conditioning provenance.

## Cameras

Camera choice is part of the generation request. Use `GTPose` when the input includes known
poses, `Rig` for a regular set of novel views, and the anchored or predicted camera helpers when
the view direction must be inferred from an image.

~~~python
from omnidimm.generation.camera import Rig

cameras = Rig(n_views=4, elevation=1.0, first_view=0)
~~~

Keep the camera convention fixed across a chain. A target that is sampled at one view index can be
used by a later step only when the later step refers to the same camera layout.

## Presets and explicit chains

The built-in task presets cover the usual workflows:

| Task or preset | Starting point and result |
| --- | --- |
| `any_to_any` | Request selected target modalities from an existing condition |
| `novel_views` | Extend an input view into additional views |
| `gen_from_2d` | Start from an image and generate a multiview or 3D result |
| `gen_from_3d` | Start from geometry and generate views or additional 3D outputs |
| `chained_2d` | Build a multiview result through successive image steps |
| `texturing` | Generate outputs around a texture or mesh input |
| `caption` | Generate the Marvel text representation |
| `retrieve` | Produce feature outputs for nearest-neighbour lookup |

An explicit chain is useful when a preset does not express the intended order:

~~~python
from omnidimm.core.address import Addr
from omnidimm.generation.camera import Rig
from omnidimm.generation.chain.run import run
from omnidimm.generation.spec import ChainSpec, Step

spec = ChainSpec.of(
    Step.of(Addr('image_cosmos', view=1), model='a2a'),
    Step.of(Addr('mesh_cube3d'), model='a2a'),
)

result = run(
    spec,
    suite,
    condition,
    cameras=Rig(n_views=2, elevation=1.0),
    seed=0,
    detokenize=True,
)
~~~

`detokenize=True` is needed when the result will be decoded or exported. A token-only run is
useful when its result is the input to another step.

## Sampling controls

Sampling parameters belong to the step that uses them:

| Parameter | Role |
| --- | --- |
| `decoding_steps` | Number of MaskGIT/ROAR or diffusion decoding steps |
| `autoregression_schemes` | Order in which token groups are decoded |
| `temps` and `temp_schedules` | Sampling temperature and its schedule |
| `cfg_scales` | Classifier-free guidance strength |
| `top_k` and `top_p` | Logit truncation |
| `use_diffusion_decoder` | Selects a diffusion decoder where one is available |

Start with the values in a preset and change one family of parameters at a time. Set a seed when
comparing two runs.

## Exporting a result

`tasks.produce` runs a chain, decodes its outputs, writes the requested artifacts, and records
the run:

~~~python
from omnidimm.generation import tasks

product = tasks.produce(
    'mesh_to_views',
    spec,
    suite,
    condition,
    out_dir='/path/to/output',
    seed=0,
    kinds=('png', 'text', 'provenance', 'inputs'),
)
~~~

The output directory contains `run.json` alongside the exported files. The record includes the
task name, seed, chain, model names, cameras, requested export kinds, and warnings. Keep it with
the result rather than relying on a command history.

Mesh, video, retrieval, and part exports have additional decoder or index requirements. Set
`strict=True` when a missing exporter should fail the run instead of producing a warning.

## Command-line tasks

The repository-level [`generation.py`](generation.py) wrapper is also installed as
`omnidimm-generate`. It exposes the same task presets:

~~~bash
python generation.py gen_from_3d \
  --model-pth /path/to/a2a_checkpoint.pth \
  --root /path/to/omnidimm_cache \
  --mesh /path/to/object.glb \
  --out /path/to/output

python generation.py gen_from_2d \
  --model-pth /path/to/a2a_checkpoint.pth \
  --root /path/to/omnidimm_cache \
  --image /path/to/image.png \
  --out /path/to/output

python generation.py caption \
  --model-pth /path/to/a2a_checkpoint.pth \
  --root /path/to/omnidimm_cache \
  --text 'a short object caption' \
  --out /path/to/output
~~~

Use `--outputs` with `any_to_any`, `--sr-pth` and `--super-resolution` for the SR route,
`--parts` for part decomposition, and `--strict` when degraded exports are not acceptable.
