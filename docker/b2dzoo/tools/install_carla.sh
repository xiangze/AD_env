#!/usr/bin/env bash
# Install CARLA 0.9.15 (+ AdditionalMaps, which Bench2Drive needs) into $CARLA_ROOT
# (a host directory bind-mounted rw; about 20 GB). Run as the non-root container user.
set -euo pipefail
CARLA_ROOT="${CARLA_ROOT:-/opt/carla}"
BASE=https://carla-releases.s3.us-east-005.backblazeb2.com/Linux
cd "${CARLA_ROOT}"
if [ ! -x CarlaUE4.sh ]; then
    wget -q --show-progress -c "${BASE}/CARLA_0.9.15.tar.gz" -O CARLA_0.9.15.tar.gz
    tar -xzf CARLA_0.9.15.tar.gz && rm CARLA_0.9.15.tar.gz
fi
if [ ! -f .additional_maps_imported ]; then
    mkdir -p Import
    wget -q --show-progress -c "${BASE}/AdditionalMaps_0.9.15.tar.gz" -O Import/AdditionalMaps_0.9.15.tar.gz
    bash ImportAssets.sh && touch .additional_maps_imported
fi
ls -d PythonAPI/carla/agents CarlaUE4/Content/Carla/Maps >/dev/null && echo "CARLA 0.9.15 ready at ${CARLA_ROOT}"
