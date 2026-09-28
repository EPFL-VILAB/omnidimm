#!/usr/bin/env bash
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
# Build the same environment the Dockerfile builds, in a plain venv.
#
#   python3.10 -m venv ~/omnidimm-venv
#   source ~/omnidimm-venv/bin/activate
#   bash scripts/install_pip.sh                      # core + all 21 codecs
#   INCLUDE_TRELLIS=true bash scripts/install_pip.sh # + the splat stack
#   INCLUDE_FAISS=true  bash scripts/install_pip.sh  # + retrieval
#
# This exists because `pip install -e ".[generation]"` cannot work on its own, and not for a reason
# anyone can fix in `pyproject.toml`:
#
#   1. ORDER. torch must be installed, from the cu124 index, BEFORE flash-attn, pytorch3d, the PyG
#      wheels and kaolin — they compile or resolve wheels against the torch already present. Extras
#      carry no ordering.
#   2. INDEXES. torch (cu124), the PyG wheels, kaolin and faiss each come from their own index or
#      find-links URL. A requirement string cannot name an index.
#   3. BUILD ISOLATION. pytorch3d and flash-attn must build with `--no-build-isolation` so they see
#      the installed torch. pip always resolves extras WITH isolation.
#   4. numpy. torch's cu124 wheel and utils3d both pull numpy 2.x, and this codebase needs 1.x. It
#      has to be re-asserted after them, which a dependency graph cannot express.
#
# Mirrors the Dockerfile step for step. Keep the package order and version pins in sync when either
# installation path changes.
set -euo pipefail

INCLUDE_TRELLIS="${INCLUDE_TRELLIS:-false}"
INCLUDE_FAISS="${INCLUDE_FAISS:-false}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Derived from the interpreter that is actually active, and deliberately NOT from an ambient $PIP.
# This project's own Docker image exports `PIP=$HOME/venv/bin/pip`, so a `${PIP:-...}` default silently
# installed all 12 steps into the image's venv instead of the one just created — every step reported
# success and only the final verifier noticed. Use OMNIDIMM_PIP to override on purpose.
PYTHON="$(python -c 'import sys; print(sys.executable)')"
PIP="${OMNIDIMM_PIP:-$PYTHON -m pip}"

# Refuse to install outside a venv, and refuse to install into a different one than is active. Both
# are silent-wrong-environment failures otherwise, and both are what the pod run hit.
python - <<'PY'
import os, sys
prefix, base = sys.prefix, getattr(sys, "base_prefix", sys.prefix)
if prefix == base:
    sys.exit("not inside a virtualenv — create one and `source .../bin/activate` first")
declared = os.environ.get("VIRTUAL_ENV")
if declared and os.path.realpath(declared) != os.path.realpath(prefix):
    sys.exit(f"VIRTUAL_ENV={declared} but the interpreter is {prefix}; the environment is confused")
print(f"target venv: {prefix}")
PY
# Check the target environment before installing.
$PIP --version

# Check prerequisites before building extensions.
for tool in git nvcc; do
  command -v "$tool" >/dev/null || {
    echo "!! $tool is not on PATH."
    [ "$tool" = nvcc ] && echo "   flash-attn and the TRELLIS rasterisers compile CUDA; install the CUDA 12.x toolkit."
    [ "$tool" = git ] && echo "   pytorch3d, Cosmos-Tokenizer and utils3d are installed from git."
    exit 1
  }
done

# Build settings used by flash-attn and the CUDA extensions.
export MAX_JOBS="${MAX_JOBS:-4}"
export FORCE_CUDA="${FORCE_CUDA:-1}"
export TORCH_NVCC_FLAGS="${TORCH_NVCC_FLAGS:--allow-unsupported-compiler}"

# Detect GPU architectures when possible; otherwise use the default list.
if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
  caps="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -u | tr -d ' ' | paste -sd';' -)"
  if [ -n "$caps" ]; then
    export TORCH_CUDA_ARCH_LIST="$caps"
  else
    # Use the default architecture list when nvidia-smi is unavailable.
    export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"
    echo "!! no nvidia-smi — compiling for $TORCH_CUDA_ARCH_LIST. Set TORCH_CUDA_ARCH_LIST if your GPU is not one of those."
  fi
fi
echo "compiling CUDA extensions for arch: $TORCH_CUDA_ARCH_LIST"

TORCH_INDEX="https://download.pytorch.org/whl/cu124"
PYG_LINKS="https://data.pyg.org/whl/torch-2.4.1+cu124.html"
KAOLIN_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.1_cu124.html"
UTILS3D="git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"

step() { echo; echo "=====> $*"; }

python -c "import sys; assert sys.version_info[:2] == (3, 10), f'need Python 3.10, got {sys.version}'"
step "installing into: $(python -c 'import sys; print(sys.prefix)')"

step "1/12  build prerequisites"
$PIP install --upgrade pip setuptools wheel
$PIP install ninja triton packaging "numpy == 1.*"

step "2/12  torch 2.4.1 from the cu124 index (must precede everything that compiles)"
$PIP install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url "$TORCH_INDEX"

step "3/12  accelerators — xformers pinned, flash-attn without build isolation"
$PIP install "xformers==0.0.28.post1"
$PIP install flash-attn==2.6.3 --no-build-isolation --no-cache-dir

step "4/12  PyG wheels, from the torch-2.4.1+cu124 find-links"
# Install the PyG wheels before resolving extras.
$PIP install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f "$PYG_LINKS"

step "5/12  the package and every pure-PyPI extra"
# Keep the PyG links available for transitive requirements.
$PIP install -e "${REPO}[generation,pointcloud-tokenizers,image-feature_tokenizers,fast,notebook]" \
  -f "$PYG_LINKS"

step "6/12  optuna sweep backends"
$PIP install psycopg2-binary optuna-dashboard optuna-integration

step "7/12  the requirements that must build against the installed torch"
$PIP install "git+https://github.com/facebookresearch/pytorch3d.git" --no-build-isolation
$PIP install "git+https://github.com/NVIDIA/Cosmos-Tokenizer.git"

step "8/12  the TRELLIS mesh chain (pure PyPI; the CUDA half is step 10)"
$PIP install imageio imageio-ffmpeg easydict opencv-python-headless rembg onnxruntime \
  xatlas pyvista pymeshfix igraph mediapy ftfy
$PIP install "$UTILS3D"

step "9/12  metrics and transfer extras"
$PIP install lpips piq pytorch-fid ipyplot peft "plyfile==1.0.3"

if [ "$INCLUDE_TRELLIS" = "true" ]; then
  step "10/12  TRELLIS CUDA stack — kaolin, spconv, and three git-only rasterisers"
  $PIP install kaolin -f "$KAOLIN_LINKS"
  $PIP install spconv-cu124
  # Not on PyPI in any form, so there is no requirement string for these at all.
  tmp="$(mktemp -d)"
  git clone --depth 1 https://github.com/NVlabs/nvdiffrast.git "$tmp/nvdiffrast"
  $PIP install "$tmp/nvdiffrast" --no-build-isolation
  git clone --depth 1 --recurse-submodules https://github.com/JeffreyXiang/diffoctreerast.git "$tmp/diffoctreerast"
  $PIP install "$tmp/diffoctreerast" --no-build-isolation
  git clone --depth 1 https://github.com/autonomousvision/mip-splatting.git "$tmp/mip-splatting"
  $PIP install "$tmp/mip-splatting/submodules/diff-gaussian-rasterization/" --no-build-isolation
  rm -rf "$tmp"
else
  step "10/12  skipping the TRELLIS CUDA stack (INCLUDE_TRELLIS=true to add it)"
fi

if [ "$INCLUDE_FAISS" = "true" ]; then
  step "11/12  faiss, from the NVIDIA index"
  _FAISS_WHEEL_DISABLE_CUDA_PRELOAD=1 $PIP install faiss-gpu-cu12 "numpy == 1.*" \
    --extra-index-url https://pypi.nvidia.com
else
  step "11/12  skipping faiss (INCLUDE_FAISS=true to add it)"
fi

step "12/12  re-assert what the steps above moved"
# lightning 2.2 needs this specific setuptools; the Dockerfile downgrades it twice for the same reason.
$PIP install "setuptools==59.6.0"
# Last, and in this order: the diffusers pin because a transitive dep pulls it to 0.38 (which breaks
# every DiVAE-backed codec), and numpy because torch's cu124 wheel and utils3d both pull 2.x.
$PIP install --force-reinstall --no-deps "diffusers==0.35.*" "transformers==4.49.0"
$PIP install "numpy == 1.*"

step "verifying"
python - <<'PY'
import sys
problems, checks = [], []
import numpy, torch, diffusers, transformers
checks += [
    ("torch", torch.__version__, "2.4.1+cu124"),
    ("numpy", numpy.__version__.split(".")[0], "1"),
    ("diffusers", ".".join(diffusers.__version__.split(".")[:2]), "0.35"),
    ("transformers", transformers.__version__, "4.49.0"),
]
for name, got, want in checks:
    print(f"  {name:14s} {got:16s} {'ok' if got == want else 'EXPECTED ' + want}")
    if got != want:
        problems.append(f"{name} is {got}, expected {want}")
# Verify imports required by the installed package.
for label, code in [
    ("omnidimm", "import omnidimm"),
    ("uvit/divae", "from omnidimm.tokenizers.nn.divae import DiVAE"),
    ("tokenizer loader", "from omnidimm.tokenizers import loader; assert len(loader.modalities()) == 21"),
    ("generation suite", "from omnidimm.generation.suite import ModelSuite"),
    ("labelling", "from omnidimm.data import labelling; assert labelling.PREPARE"),
    # Import a codec module as well as the lazy registry.
    ("ulip encoder",
     "from omnidimm.tokenizers.ulip.adapted_ulip.models.pointbert import point_encoder"),
    ("object lists", "from omnidimm.data.indices.object_index import objects; assert len(objects('test')) == 48418"),
    ("pytorch3d", "import pytorch3d"),
    ("flash-attn", "import flash_attn"),
    ("cosmos", "import cosmos_tokenizer"),
]:
    try:
        exec(code, {})
        print(f"  {label:18s} ok")
    except Exception as exc:
        print(f"  {label:18s} FAIL {type(exc).__name__}: {exc}")
        problems.append(f"{label}: {type(exc).__name__}")
print()
if problems:
    sys.exit("INCOMPLETE:\n  - " + "\n  - ".join(problems))
print("environment matches the Dockerfile's for everything checked")
PY
