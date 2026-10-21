#!/usr/bin/env bash
# Lay out the selected code tree the way Bench2Drive expects (idempotent; sourced/called by
# entrypoint.sh and run_closedloop.sh):
#   $BENCH2DRIVE_ROOT/Bench2DriveZoo        -> $ZOO_ROOT  (b2dzoo or hydranext tree)
#   $BENCH2DRIVE_ROOT/leaderboard/team_code/ -> upstream team_code/*.py + AD_env closedloop agents
# Links live in the container layer, so b2d-zoo and b2d-hydranext do not interfere.
set -euo pipefail
: "${ZOO_ROOT:?ZOO_ROOT is not set}"
: "${BENCH2DRIVE_ROOT:=/workspace/Bench2Drive}"
: "${AD_CLOSEDLOOP_ROOT:=/workspace/ad_closedloop}"

[ -f "${ZOO_ROOT}/setup.py" ] || { echo "[b2d_links] ${ZOO_ROOT} is not a Bench2DriveZoo tree" >&2; exit 1; }
ln -sfn "${ZOO_ROOT}" "${BENCH2DRIVE_ROOT}/Bench2DriveZoo"
tc="${BENCH2DRIVE_ROOT}/leaderboard/team_code"
mkdir -p "${tc}"
find "${tc}" -maxdepth 1 -type l -delete
for f in "${ZOO_ROOT}"/team_code/*.py "${AD_CLOSEDLOOP_ROOT}"/team_code/*.py; do
    [ -e "$f" ] && ln -sfn "$f" "${tc}/$(basename "$f")"
done
