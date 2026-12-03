# syntax=docker/dockerfile:1
# ============================================================================
# b2dzoo-acados — b2dzoo:latest + acados (B2D_CONTROLLER=acados in the CARLA closed loop, C3)
#
# An overlay on the existing b2dzoo image instead of rebuilding it with WITH_ACADOS=1
# (that rebuilds the mmcv CUDA ops from scratch, ~1 h and ~28 GB of build cache).
# Same acados version and steps as the WITH_ACADOS branch of docker/b2dzoo.Dockerfile, plus
# the tera renderer (t_renderer) that acados_template needs for code generation: without it,
# acados_template asks "download? y/N" on stdin and a non-interactive run hangs (A5).
#
#   make b2d-build-acados                    # -> b2dzoo-acados:latest
#   B2D_IMAGE=b2dzoo-acados:latest make b2d-eval CONTROLLER=acados ...
# ============================================================================
ARG BASE_IMAGE=b2dzoo:latest
FROM ${BASE_IMAGE}

ARG ACADOS_REF=v0.4.0
# acados_template/utils.py TERA_VERSION for acados v0.4.0
ARG TERA_VERSION=0.0.34

USER root
COPY docker/b2dzoo/constraints.txt /tmp/constraints.txt
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN git clone https://github.com/acados/acados.git /opt/acados \
    && cd /opt/acados && git checkout ${ACADOS_REF} && git submodule update --recursive --init \
    && mkdir -p build && cd build \
    && cmake -DACADOS_WITH_QPOASES=ON -DACADOS_INSTALL_DIR=/opt/acados .. && make install -j4 \
    && cd / && rm -rf /opt/acados/build \
    && python -c "import urllib.request as u; u.urlretrieve('https://github.com/acados/tera_renderer/releases/download/v${TERA_VERSION}/t_renderer-v${TERA_VERSION}-linux', '/opt/acados/bin/t_renderer')" \
    && chmod +x /opt/acados/bin/t_renderer \
    # numpy stays 1.20.0 (numba 0.48 in the base image needs it)
    && pip install --no-cache-dir -c /tmp/constraints.txt -e /opt/acados/interfaces/acados_template \
    && python -c "import numpy, acados_template; assert numpy.__version__ == '1.20.0', numpy.__version__" \
    # code generation writes c_generated_code / acados_ocp.json next to the caller; let the user build there
    && chown -R b2d:b2d /opt/acados && rm /tmp/constraints.txt
ENV ACADOS_SOURCE_DIR=/opt/acados ACADOS_INSTALL_DIR=/opt/acados \
    LD_LIBRARY_PATH=/opt/acados/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
USER b2d
