#!/usr/bin/env bash
# b2dzoo image entrypoint: lay out the selected tree (ZOO_ROOT) for Bench2Drive and run the command.
set -e
bash /workspace/tools/b2d_links.sh || echo "[entrypoint] WARN: b2d_links failed (ZOO_ROOT=${ZOO_ROOT})"
if [ ! -x "${CARLA_ROOT}/CarlaUE4.sh" ]; then
    echo "[entrypoint] NOTE: ${CARLA_ROOT}/CarlaUE4.sh not found. Install CARLA with 'make b2d-carla' (needed only for closed-loop runs)."
fi
exec "$@"
