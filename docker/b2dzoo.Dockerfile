# syntax=docker/dockerfile:1.6
# =============================================================================
# docker/b2dzoo.Dockerfile — Bench2DriveZoo base image for UniAD / VAD / Hydra-NeXt, closed-loop (CARLA)
#
#   One image, two code trees:
#     /workspace/zoo/b2dzoo     <- submodule Bench2DriveZoo (UniAD, VAD, BEVFormer)
#     /workspace/zoo/hydranext  <- submodule Hydra-NeXt (a Bench2DriveZoo fork; both ship
#                                  packages named `mmcv` / `adzoo`, so they cannot share one
#                                  pip install)
#   Neither tree is pip-installed. The CUDA ops are built in place (build_ext --inplace), and each
#   service selects one tree through ZOO_ROOT / PYTHONPATH (see compose/b2dzoo.yml).
#
#   Closed-loop runtime: Bench2Drive (submodule) leaderboard + scenario_runner.
#   The CARLA 0.9.15 binaries are mounted from the host (/opt/carla; make b2d-carla installs them),
#   so the image does not carry 16 GB. The Bench2Drive evaluator launches CarlaUE4.sh itself, and
#   UE4 refuses to run as root, so the runtime user is non-root (USER_UID).
#
#   stack: CUDA 11.8 / cuDNN 8 / Ubuntu 20.04 (gcc 9.4, which Bench2DriveZoo recommends)
#          Miniforge env b2d_zoo (Python 3.8, which Bench2DriveZoo requires)
#          torch 2.0.1+cu118 / numpy 1.20.0 / numba 0.48.0
#
#   build context = AD_env root; docker/b2dzoo.Dockerfile.dockerignore limits what is sent.
# =============================================================================
ARG CUDA_IMAGE=nvidia/cuda:11.8.0-cudnn8-devel-ubuntu20.04
FROM ${CUDA_IMAGE}

ARG MINIFORGE_VERSION=24.11.3-0
ARG TORCH_CUDA_ARCH_LIST="8.6"
# Trees to compile (one takes about 20-40 min). Use "b2dzoo" alone if you do not need Hydra-NeXt.
ARG BUILD_ZOOS="b2dzoo hydranext"
ARG USER_UID=1000
ARG USER_GID=1000
# 1 = also build acados (for B2D_CONTROLLER=acados)
ARG WITH_ACADOS=0
ARG ACADOS_REF=v0.4.0

ENV DEBIAN_FRONTEND=noninteractive TZ=Asia/Tokyo LANG=C.UTF-8 LC_ALL=C.UTF-8 \
    PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# ---- OS packages: build tools + CARLA 0.9.15 server/client runtime ------------------
#   libvulkan1 / vulkan-utils : the UE4 Vulkan renderer (-RenderOffScreen); vulkaninfo for diagnosis
#   libomp5 / xdg-user-dirs / libsdl2 : CARLA server runtime
#   libpng16-16 / libjpeg8 / libtiff5 : the carla PythonAPI egg
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl wget git rsync unzip tar pigz tzdata less vim procps \
        build-essential ninja-build cmake pkg-config \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libgeos-dev \
        libpng16-16 libjpeg8 libtiff5 \
        libvulkan1 vulkan-utils libomp5 xdg-user-dirs libsdl2-2.0-0 fontconfig \
    && rm -rf /var/lib/apt/lists/*

# ---- non-root runtime user (UE4/CARLA refuses to run as root). UID/GID = host user (make b2d-build)
RUN (getent group ${USER_GID} >/dev/null || groupadd -g ${USER_GID} b2d) \
    && useradd -m -u ${USER_UID} -g ${USER_GID} -s /bin/bash b2d \
    && mkdir -p /workspace /opt/carla && chown ${USER_UID}:${USER_GID} /workspace /opt/carla

# ---- Miniforge (conda-forge only) + env b2d_zoo -----------------------------
ENV CONDA_DIR=/opt/conda
ENV PATH=${CONDA_DIR}/bin:${PATH}
RUN ( wget -q "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-$(uname -m).sh" -O /tmp/miniforge.sh \
        || wget -q "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh" -O /tmp/miniforge.sh ) \
    && bash /tmp/miniforge.sh -b -p ${CONDA_DIR} && rm /tmp/miniforge.sh \
    && conda config --system --set auto_update_conda false \
    && conda config --system --set channel_priority strict
COPY docker/b2dzoo/environment.yml /tmp/environment.yml
RUN conda env create -f /tmp/environment.yml && conda clean -afy && rm /tmp/environment.yml
ENV CONDA_DEFAULT_ENV=b2d_zoo CONDA_PREFIX=${CONDA_DIR}/envs/b2d_zoo
ENV PATH=${CONDA_PREFIX}/bin:${PATH}

# ---- PyTorch cu118 (pinned first, then held by constraints.txt) --------------
RUN pip install --index-url https://download.pytorch.org/whl/cu118 \
        torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    && pip install ninja packaging "setuptools<70" wheel

# ---- Python deps: Bench2DriveZoo requirements + leaderboard/Hydra-NeXt extras ----
COPY docker/b2dzoo/constraints.txt docker/b2dzoo/requirements-extra.txt /tmp/req/
COPY Bench2DriveZoo/requirements.txt /tmp/req/b2dzoo-requirements.txt
RUN pip install -c /tmp/req/constraints.txt \
        -r /tmp/req/b2dzoo-requirements.txt -r /tmp/req/requirements-extra.txt \
    && python -c "import torch, numpy, numba; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'numpy', numpy.__version__, 'numba', numba.__version__); assert numpy.__version__ == '1.20.0'"

# ---- Code trees + in-place CUDA ops build -------------------------------------
COPY docker/b2dzoo/patches/ /opt/ad_env/patches/
COPY --chown=${USER_UID}:${USER_GID} Bench2DriveZoo/ /workspace/zoo/b2dzoo/
COPY --chown=${USER_UID}:${USER_GID} Hydra-NeXt/     /workspace/zoo/hydranext/
RUN for z in b2dzoo hydranext; do \
        test -f /workspace/zoo/$z/setup.py || { echo "ERROR: /workspace/zoo/$z is empty. Run: git submodule update --init Bench2DriveZoo Hydra-NeXt Bench2Drive"; exit 1; }; \
        python /opt/ad_env/patches/patch_setup_force_cuda.py /workspace/zoo/$z/setup.py; \
    done
ENV FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" CUDA_HOME=/usr/local/cuda MAX_JOBS=4
RUN for z in ${BUILD_ZOOS}; do \
        echo "==== building CUDA ops: $z (TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST})" \
        && cd /workspace/zoo/$z \
        && python setup.py build_ext --inplace \
        && rm -rf build \
        && ls mmcv/_ext*.so mmcv/ops/iou3d_det/iou3d_cuda*.so mmcv/ops/roiaware_pool3d/roiaware_pool3d_ext*.so \
        || exit 1; \
    done

# ---- Bench2Drive (leaderboard / scenario_runner) + AD_env control code -------
COPY --chown=${USER_UID}:${USER_GID} Bench2Drive/ /workspace/Bench2Drive/
RUN test -f /workspace/Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py \
    && python /opt/ad_env/patches/patch_leaderboard.py \
         /workspace/Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py \
    && install -d -o ${USER_UID} -g ${USER_GID} /workspace/Bench2Drive/leaderboard/team_code
COPY --chown=${USER_UID}:${USER_GID} e2e_mpc_bridge/ /workspace/ad_control/e2e_mpc_bridge/
COPY --chown=${USER_UID}:${USER_GID} src/control/lqr_tracker.py /workspace/ad_control/
COPY --chown=${USER_UID}:${USER_GID} src/adenv/      /workspace/ad_control/adenv/
COPY --chown=${USER_UID}:${USER_GID} closedloop/     /workspace/ad_closedloop/

# ---- optional: acados (B2D_CONTROLLER=acados) --------------------------------
RUN if [ "${WITH_ACADOS}" = "1" ]; then \
        git clone https://github.com/acados/acados.git /opt/acados \
        && cd /opt/acados && git checkout ${ACADOS_REF} && git submodule update --recursive --init \
        && mkdir -p build && cd build \
        && cmake -DACADOS_WITH_QPOASES=ON -DACADOS_INSTALL_DIR=/opt/acados .. && make install -j4 \
        && pip install -e /opt/acados/interfaces/acados_template \
        && rm -rf /opt/acados/build; \
    fi
ENV ACADOS_SOURCE_DIR=/opt/acados ACADOS_INSTALL_DIR=/opt/acados \
    LD_LIBRARY_PATH=/opt/acados/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64

# ---- runtime environment -----------------------------------------------------
#   CARLA_ROOT          : host CARLA 0.9.15 (bind mount, rw: UE4 writes CarlaUE4/Saved)
#   ZOO_ROOT/PYTHONPATH : set per service in compose/b2dzoo.yml (b2dzoo or hydranext)
ENV CARLA_ROOT=/opt/carla \
    BENCH2DRIVE_ROOT=/workspace/Bench2Drive \
    LEADERBOARD_ROOT=/workspace/Bench2Drive/leaderboard \
    SCENARIO_RUNNER_ROOT=/workspace/Bench2Drive/scenario_runner \
    AD_CONTROL_ROOT=/workspace/ad_control \
    AD_CLOSEDLOOP_ROOT=/workspace/ad_closedloop \
    ZOO_ROOT=/workspace/zoo/b2dzoo \
    B2D_EVAL_ROOT=/workspace/eval \
    IS_BENCH2DRIVE=True \
    CHALLENGE_TRACK_CODENAME=SENSORS

COPY docker/b2dzoo/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY --chown=${USER_UID}:${USER_GID} docker/b2dzoo/tools/ /workspace/tools/
RUN chmod +x /usr/local/bin/entrypoint.sh /workspace/tools/*.sh \
    && install -d -o ${USER_UID} -g ${USER_GID} /workspace/eval /workspace/ckpts \
    && echo 'cd ${BENCH2DRIVE_ROOT}' >> /home/b2d/.bashrc

USER b2d
WORKDIR /workspace/Bench2Drive
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["sleep", "infinity"]
