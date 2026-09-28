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
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04
LABEL maintainer "Toskov Jason <jason.toskov@epfl.ch>"

# Build profile knobs — flip to false at build time for a faster image when
# you don't need the corresponding modality / pipeline:
#
#   docker build --build-arg INCLUDE_TRELLIS=false --build-arg INCLUDE_FAISS=false .
#
# - INCLUDE_TRELLIS  drops the trellis tokenizer's graphics extensions
#                    (nvdiffrast / diffoctreerast / mip-splatting / kaolin /
#                    spconv). Saves ~15 minutes + ~3 GB.
# - INCLUDE_FAISS    drops faiss-gpu (only retrieval needs it).
ARG INCLUDE_TRELLIS=true
ARG INCLUDE_FAISS=true

## user: root permission
USER root

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
  cmake \
  make\
  vim \
  htop \
  locales \
  unzip \
  wget \
  curl \
  ca-certificates \
  sudo \
  git \
  nano \
  psmisc \
  screen \
  tmux \
  zsh \
  netcat \
  gcc \
  g++-10 \
  htop \
  bzip2 \
  parallel \
  ffmpeg \
  ninja-build \
  build-essential \
  imagemagick \
  python3-dev \
  python3-venv \
  software-properties-common \
  && rm -rf /var/lib/apt/lists/*

# For rendering
RUN apt-get update && apt-get install -y \
  libgl1-mesa-dev \
  libglu1-mesa-dev \
  libosmesa6-dev \
  mesa-utils \
  xvfb \
  freeglut3-dev \
  libegl1 \
  libgl1 \
  libglu1-mesa \
  libgles2-mesa \
  libnvidia-egl-wayland1 \
  x11-apps\
  && rm -rf /var/lib/apt/lists/*

# For colmap
RUN apt-get update && apt-get install -y \
  libboost-program-options-dev \
  libboost-filesystem-dev \
  libboost-graph-dev \
  libboost-system-dev \
  libeigen3-dev \
  libfreeimage-dev \
  libmetis-dev \
  libgoogle-glog-dev \
  libgtest-dev \
  libsqlite3-dev \
  libglew-dev \
  qtbase5-dev \
  libqt5opengl5-dev \
  libcgal-dev \
  libceres-dev \
  libx11-6 \
  libssl-dev \
  libffi-dev \
  libfreetype6 \
  libgl1-mesa-glx \
  libxi6 \
  libxrender1 \
  libsm6 \
  libxext6 \
  man-db \
  manpages-posix \
  liblz4-dev \
  && rm -rf /var/lib/apt/lists/*

# From apple env
RUN apt-get update && apt-get install -y \
  libblas3 \
  liblapack3 \
  libstdc++6 \
  libjpeg-turbo8-dev \
  libcurl4-openssl-dev \
  uuid-dev \
  zlib1g-dev \
  libpulse-dev \
  s3fs \
  && rm -rf /var/lib/apt/lists/*

# Extra storage handling installs
RUN curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg
RUN echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" | tee -a /etc/apt/sources.list.d/google-cloud-sdk.list
RUN apt-get update && apt-get install -y \
  rclone \
  google-cloud-cli \
  && rm -rf /var/lib/apt/lists/*

# For Git LFS
RUN curl -s https://packagecloud.io/install/repositories/github/git-lfs/script.deb.sh | /bin/bash
RUN apt-get update && apt-get install -y git-lfs && rm -rf /var/lib/apt/lists/*

# Configure environments.
RUN echo "en_US.UTF-8 UTF-8" > /etc/locale.gen && locale-gen


# Create and activate a virtual environment
ENV VIRTUAL_ENV=$HOME/venv
RUN python3 -m venv --system-site-packages $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Where a mounted checkout lands. The image carries the dependencies, not the code: nothing is COPYed
# in, so `docker run` has to mount the repo (`-v "$PWD":/workspace`) and `pip install -e .` runs
# against that mount. Declaring the directory here means the mount, the working directory and the
# documented `pip install -e .` all agree without the caller passing `-w`.
WORKDIR /workspace

ENV PYTHON=$VIRTUAL_ENV/bin/python \
  PIP=$VIRTUAL_ENV/bin/pip

RUN $PIP install --upgrade pip setuptools wheel

RUN $PIP install ninja triton packaging numpy==1.*

# Ipython things
RUN $PIP install ipykernel ipywidgets ipdb ipython jupyter

# Set proper CUDA environment + cuda flags
ENV CUDA_HOME=/usr/local/cuda-12.4 \
  PATH=$CUDA_HOME/bin:$PATH \
  LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH \
  TORCH_CUDA_ARCH_LIST="8.0;9.0" \
  TORCH_NVCC_FLAGS="-allow-unsupported-compiler" \
  FORCE_CUDA="1"

# Install torch
RUN $PIP install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124

# Install accelerators
RUN $PIP install "xformers==0.0.28.post1"
RUN MAX_JOBS=4 $PIP install flash-attn==2.6.3 --no-build-isolation --no-cache-dir

# Core omnidimm dependencies
RUN $PIP install \
    "tqdm >= 4.65" \
    "open3d >= 0.18.0" \
    "pydantic >= 2.7.1" \
    "numpy == 1.*" \
    "tokenizers" \
    "braceexpand" \
    "einops" \
    "trimesh >= 4" \
    "rtree >= 1" \
    "scipy >= 1.10.1" \
    "torch >= 1.7.0" \
    "torchvision >= 0.8" \
    "hydra-core >= 1.2" \
    "wandb" \
    "objaverse" \
    "webdataset" \
    "accelerate" \
    "torchmetrics[image]" \
    "orjson" \
    "optuna"

# Optuna things
RUN $PIP install "psycopg2-binary" "optuna-dashboard" "optuna-integration"

# Specific transformers version
RUN $PIP install transformers==4.49.0

# Special cuda things for general tokenizers
RUN $PIP install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.4.1+cu124.html
RUN $PIP install "git+https://github.com/facebookresearch/pytorch3d.git" --no-build-isolation

# 2D tokenizers
RUN $PIP install numpy==1.* diffusers==0.35.* transformers==4.49.0 opencv-python ftfy --no-build-isolation
RUN $PIP install "git+https://github.com/NVIDIA/Cosmos-Tokenizer.git"

# Text tokenizers
RUN $PIP install sentencepiece blobfile tiktoken

# Downgrade setuptools (for lightning 2.2)
RUN $PIP install setuptools==59.6.0

# SDF tokenizers
RUN $PIP install "scikit-image" "PyMCubes" "numpy == 1.*"

# Nerf tokenizers
RUN $PIP install \
    "lpips" \
    "omegaconf" \
    "transformers==4.49.0" \
    "safetensors" \
    "imageio[ffmpeg]" \
    "einops >= 0.7.0" \
    "PyMCubes" \
    "megfile" \
    "opencv-python" \
    "optimum" \
    "httpx[socks]" \
    "tensorboard" \
    "torchio" \
    "monai" \
    "numpy == 1.*"

# ULIP tokenizers
#
# `knn_cuda` used to be installed here from a GitHub release URL. That URL is a 404 — the
# `unlimblue/KNN_CUDA` repo and its releases are both gone — so the line failed this build outright
# rather than degrading anything. Nothing that ships needs it: the only import left is an unused one
# on a DGCNN branch the ULIP tokenizer never enters.
RUN $PIP install \
    "easydict" \
    "timm" \
    "ftfy" \
    "regex" \
    "pyyaml_env_tag" \
    "h5py" \
    "termcolor" \
    "lmdb" \
    "open-clip-torch" \
    "numpy == 1.*"

# Partfield tokenizers
RUN $PIP install \
    "psutil" \
    "lightning==2.2" \
    "h5py" \
    "yacs" \
    "scikit-image" \
    "loguru" \
    "boto3" \
    "mesh2sdf" \
    "plyfile" \
    "libigl" \
    "polyscope" \
    "potpourri3d" \
    "simple_parsing" \
    "arrgh" \
    "vtk" \
    "diffusers==0.35.*" \
    "numpy == 1.*"

# Cube3d tokenizers
RUN $PIP install \
    "transformers==4.49.0" \
    "warp-lang" \
    "accelerate>=0.26.0" \
    "scikit-image" \
    "huggingface_hub[cli]" \
    "numpy == 1.*"

# Rendering
RUN $PIP install \
    "pyrender" \
    "pyvirtualdisplay" \
    "pyglet<2" \
    "numpy == 1.*"

# Trellis tokenizer setup
RUN $PIP install \
  imageio \
  imageio-ffmpeg \
  easydict \
  opencv-python-headless \
  rembg \
  onnxruntime \
  xatlas \
  pyvista \
  pymeshfix \
  igraph \
  transformers==4.49.0 \
  numpy==1.*

RUN $PIP install "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"

RUN if [ "$INCLUDE_TRELLIS" = "true" ]; then \
    $PIP install kaolin -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.1_cu124.html ; \
  fi

# Needed to build these packages
RUN $PIP install --upgrade setuptools wheel pip

RUN if [ "$INCLUDE_TRELLIS" = "true" ]; then \
    mkdir -p /tmp/extensions && \
    git clone https://github.com/NVlabs/nvdiffrast.git /tmp/extensions/nvdiffrast && \
    $PIP install /tmp/extensions/nvdiffrast --no-build-isolation && \
    rm -rf /tmp/extensions ; \
  fi

RUN if [ "$INCLUDE_TRELLIS" = "true" ]; then \
    mkdir -p /tmp/extensions && \
    git clone --recurse-submodules https://github.com/JeffreyXiang/diffoctreerast.git /tmp/extensions/diffoctreerast && \
    $PIP install /tmp/extensions/diffoctreerast --no-build-isolation && \
    rm -rf /tmp/extensions ; \
  fi

RUN if [ "$INCLUDE_TRELLIS" = "true" ]; then \
    mkdir -p /tmp/extensions && \
    git clone https://github.com/autonomousvision/mip-splatting.git /tmp/extensions/mip-splatting && \
    $PIP install /tmp/extensions/mip-splatting/submodules/diff-gaussian-rasterization/ --no-build-isolation && \
    rm -rf /tmp/extensions ; \
  fi

RUN $PIP install ftfy mediapy
RUN if [ "$INCLUDE_TRELLIS" = "true" ]; then $PIP install spconv-cu124 ; fi

# Install FAISS
RUN if [ "$INCLUDE_FAISS" = "true" ]; then \
    _FAISS_WHEEL_DISABLE_CUDA_PRELOAD=1 $PIP install faiss-gpu-cu12 numpy==1.* --extra-index-url https://pypi.nvidia.com ; \
  fi

# Downgrade setuptools (for lightning 2.2)
RUN $PIP install setuptools==59.6.0

# Extra generic installs for generation (metrics etc.)
RUN $PIP install \
  "lpips" \
  "piq" \
  "pytorch-fid" \
  "ipyplot" \
  "numpy == 1.*"

# Transfers installs
RUN $PIP install \
  "peft" \
  "plyfile==1.0.3" \
  "numpy == 1.*"

# Set up ipykernel for the virtual venv
RUN $PYTHON -m ipykernel install --user --name py310

# Re-assert the version-sensitive pins, LAST, and fail the build if they did not take.
#
# `diffusers==0.35.*` and `transformers==4.49.0` are installed earlier, but a later step pulls
# diffusers forward as a transitive dependency: the image built from this file shipped 0.38.0. That
# breaks three codecs and does it invisibly — diffusers >= 0.36 defines `_wrapped_flash_attn_3` with
# `torch.library.custom_op` at import time, torch 2.4.1's `infer_schema` rejects its PEP-604
# annotations, and so `diffusers.models.unets.unet_2d_blocks` raises. `tokenizers/nn/uvit.py` imports
# it, `nn/divae.py` imports uvit, and every DiVAE-backed codec (`partfield`, `canny_edges`,
# `normals_v2@224`) then fails to instantiate. Hydra reports that as "Error locating target", which
# reads like a missing module rather than a version conflict.
#
# `--no-deps` so re-pinning cannot itself perturb numpy/torch/huggingface-hub, and the assert is what
# makes the next drift a red build instead of three silently dead modalities.
RUN $PIP install --force-reinstall --no-deps "diffusers==0.35.*" "transformers==4.49.0"
# The import matters as much as the version: it is the import that fails on a bad pin.
RUN $PYTHON -c "import diffusers, transformers; \
  from diffusers.models.unets.unet_2d_blocks import DownBlock2D; \
  assert diffusers.__version__.startswith('0.35.'), 'diffusers ' + diffusers.__version__; \
  assert transformers.__version__ == '4.49.0', 'transformers ' + transformers.__version__; \
  print('pins OK:', diffusers.__version__, transformers.__version__)"

# Dump important env variables to .bashrc (rcp seems to make these not exist anymore)
RUN echo "export VIRTUAL_ENV=$HOME/venv" >> $HOME/.bashrc && \
  echo "export PYTHON=$VIRTUAL_ENV/bin/python" >> $HOME/.bashrc && \
  echo "export PIP=$VIRTUAL_ENV/bin/pip" >> $HOME/.bashrc && \
  echo "export PATH=$CUDA_HOME/bin:$PATH" >> $HOME/.bashrc && \
  echo "export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH" >> $HOME/.bashrc && \
  echo "export CUDA_HOME=$CUDA_HOME" >> $HOME/.bashrc && \
  echo "export PATH=$VIRTUAL_ENV/bin:$PATH" >> $HOME/.bashrc && \
  echo "export FORCE_CUDA=1" >> $HOME/.bashrc && \
  echo "export TORCH_CUDA_ARCH_LIST='8.0;9.0'" >> $HOME/.bashrc && \
  echo "export TORCH_NVCC_FLAGS='-allow-unsupported-compiler'" >> $HOME/.bashrc

# Start in the venv. `$VIRTUAL_ENV`, not a literal path — this used to say `/opt/venv/bin/activate`,
# which does not exist (the venv is at `$HOME/venv`, set above). `source` failed, `&&` short-circuited,
# and `docker run -it omnidimm` exited immediately instead of giving anyone a shell.
CMD ["/bin/bash", "-c", "source \"$VIRTUAL_ENV/bin/activate\" && exec /bin/bash"]