#!/usr/bin/env bash
# =============================================================================
# run_closedloop.sh — Bench2Drive closed-loop evaluation for one GPU (UniAD / VAD / Hydra-NeXt)
#
#   run_closedloop.sh <algo> [routes]
#     algo   : uniad_tiny | uniad_base | vad | hydranext
#     routes : dev10 (default, 10 routes, smoke test) | 220 (official Bench2Drive-220) | <path.xml>
#              | <name> or <ids.txt>: Bench2Drive-220 route ids (closedloop/routes/<name>.txt, e.g. stopline10)
#
#   environment (make/b2dzoo.mk passes these):
#     B2D_CONTROLLER   pid | lqr | simple | acados  (default pid = upstream behaviour)
#     B2D_LONGITUDINAL pid | model                  (default pid)
#     TAG              output directory name (default <algo>_<controller>_<routes>)
#     GPU_RANK         GPU index inside the container (default 0)
#     B2D_MODEL_GPU    GPU (container index) for the planner / CUDA      (default GPU_RANK)
#     B2D_CARLA_GPU    GPU (container index) CARLA renders on (Vulkan)   (default GPU_RANK)
#                      With GPU_B2D="0,1" in .env, B2D_MODEL_GPU=0 B2D_CARLA_GPU=1 puts the
#                      model and CARLA on different physical GPUs.
#     MAX_RESTARTS     restarts after a CARLA crash (default 20; RESUME skips finished routes)
#     CARLA_EXTERNAL=1 + CARLA_HOST/CARLA_PORT : use an already running CARLA server
#     CARLA_QUALITY    Low | Epic (default: unset = CARLA's default, Epic). Low needs much less
#                      VRAM (CARLA + model on one 12 GB GPU), but the camera images differ from
#                      the Epic data the models were trained on: compare Low runs only with Low
#                      runs, never with published Bench2Drive scores. Default TAG gets "_low".
#
#   output: $B2D_EVAL_ROOT/<TAG>/
#     result.json          leaderboard checkpoint (per-route records)
#     save/<save_name>/    metric_info.json + meta/*.json (images only with B2D_SAVE_IMAGES=1)
#     logs/attempt_N.log
#     summary.json         DS / SR / infractions (+ efficiency/smoothness, + ability for 220)
#
# Replaces upstream leaderboard/scripts/run_evaluation*.sh, which hard-code CARLA_ROOT=YOUR_CARLA_PATH
# and an 8-GPU split.
# =============================================================================
set -uo pipefail

ALGO="${1:?usage: run_closedloop.sh <uniad_tiny|uniad_base|vad|hydranext> [dev10|220|routes.xml|ids-name]}"
ROUTES_ARG="${2:-${ROUTES:-dev10}}"
CONTROLLER="${B2D_CONTROLLER:-pid}"
GPU_RANK="${GPU_RANK:-0}"
MODEL_GPU="${B2D_MODEL_GPU:-${GPU_RANK}}"
CARLA_GPU="${B2D_CARLA_GPU:-${GPU_RANK}}"
MAX_RESTARTS="${MAX_RESTARTS:-20}"
B2D="${BENCH2DRIVE_ROOT:-/workspace/Bench2Drive}"
CKPT_DIR="${CKPT_DIR:-/workspace/ckpts}"
EVAL_ROOT="${B2D_EVAL_ROOT:-/workspace/eval}"
TOOLS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# A route-id list (closedloop/routes/<name>.txt, e.g. stopline10 from make lanelet2-routes): the
# routes with those ids are copied from bench2drive220.xml into <eval>/routes/<name>.xml.
AD_ROUTES="${AD_ROUTES:-/workspace/ad_closedloop/routes}"
case "${ROUTES_ARG}" in
    dev10) ROUTES_XML="${B2D}/leaderboard/data/drivetransformer_bench2drive_dev10.xml"; RNAME=dev10 ;;
    220)   ROUTES_XML="${B2D}/leaderboard/data/bench2drive220.xml"; RNAME=b2d220 ;;
    *.txt|*/*.txt) IDS="$(readlink -f "${ROUTES_ARG}")"; RNAME="$(basename "${ROUTES_ARG}" .txt)" ;;
    *)     if [ -f "${AD_ROUTES}/${ROUTES_ARG}.txt" ]; then IDS="${AD_ROUTES}/${ROUTES_ARG}.txt"; RNAME="${ROUTES_ARG}"
           else ROUTES_XML="$(readlink -f "${ROUTES_ARG}")"; RNAME="$(basename "${ROUTES_ARG}" .xml)"; fi ;;
esac
if [ -n "${IDS:-}" ]; then
    mkdir -p "${EVAL_ROOT}/routes"
    ROUTES_XML="${EVAL_ROOT}/routes/${RNAME}.xml"
    python - "${IDS}" "${B2D}/leaderboard/data/bench2drive220.xml" "${ROUTES_XML}" <<'PY' || exit 2
import sys, xml.etree.ElementTree as ET
ids = [l.split("#")[0].strip() for l in open(sys.argv[1])]
ids = [i for i in ids if i]
root = ET.parse(sys.argv[2]).getroot()
by_id = {r.get("id"): r for r in root.iter("route")}
missing = [i for i in ids if i not in by_id]
if missing:
    sys.exit("route ids not in bench2drive220.xml: %s" % missing)
out = ET.Element("routes")
for i in ids:
    out.append(by_id[i])
ET.ElementTree(out).write(sys.argv[3])
print("routes: %d ids from %s -> %s" % (len(ids), sys.argv[1], sys.argv[3]))
PY
fi
[ -f "${ROUTES_XML}" ] || { echo "routes not found: ${ROUTES_XML}"; exit 2; }

case "${ALGO}" in
    uniad_tiny) NEED_ZOO=b2dzoo;    AGENT=ad_uniad_agent.py
                CFG=Bench2DriveZoo/adzoo/uniad/configs/stage2_e2e/tiny_e2e_b2d.py; CKPT=uniad_tiny_b2d.pth ;;
    uniad_base) NEED_ZOO=b2dzoo;    AGENT=ad_uniad_agent.py
                CFG=Bench2DriveZoo/adzoo/uniad/configs/stage2_e2e/base_e2e_b2d.py; CKPT=uniad_base_b2d.pth ;;
    vad)        NEED_ZOO=b2dzoo;    AGENT=ad_vad_agent.py
                CFG=Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py;   CKPT=vad_b2d_base.pth ;;
    hydranext)  NEED_ZOO=hydranext; AGENT=ad_hydranext_agent.py
                CFG=Bench2DriveZoo/adzoo/vad/configs/hydra_next/hydra_next_eval.py; CKPT=hydra_next.pth ;;
    *) echo "unknown algo: ${ALGO}"; exit 2 ;;
esac

if [ "$(basename "${ZOO_ROOT}")" != "${NEED_ZOO}" ]; then
    echo "ERROR: ${ALGO} needs the ${NEED_ZOO} tree but ZOO_ROOT=${ZOO_ROOT}."
    echo "       Use the b2d-zoo service for uniad/vad and b2d-hydranext for hydranext (make b2d-eval does this)."
    exit 2
fi
[ -f "${CKPT_DIR}/${CKPT}" ] || { echo "checkpoint missing: ${CKPT_DIR}/${CKPT} (make b2d-weights)"; exit 2; }
if [ "${ALGO}" = hydranext ] && [ ! -f "${ZOO_ROOT}/data/infos/train_4096_t2d_latestv2.pkl" ]; then
    echo "missing ${ZOO_ROOT}/data/infos/train_4096_t2d_latestv2.pkl (make b2d-weights)"; exit 2
fi
if [ "${CARLA_EXTERNAL:-0}" != 1 ] && [ ! -x "${CARLA_ROOT}/CarlaUE4.sh" ]; then
    echo "CARLA not found at ${CARLA_ROOT} (make b2d-carla)"; exit 2
fi

# The evaluator builds CARLA's command from $CARLA_ROOT/CarlaUE4.sh with fixed arguments
# (upstream, not editable), so for CARLA_QUALITY point it at a wrapper that appends the flag.
QSUFFIX=""
if [ -n "${CARLA_QUALITY:-}" ]; then
    case "${CARLA_QUALITY}" in Low|Epic) ;; *) echo "CARLA_QUALITY must be Low or Epic"; exit 2 ;; esac
    [ "${CARLA_EXTERNAL:-0}" = 1 ] && { echo "CARLA_QUALITY is not applied with CARLA_EXTERNAL=1"; exit 2; }
    QDIR="$(mktemp -d /tmp/carla_q.XXXX)"
    printf '#!/bin/sh\nexec "%s/CarlaUE4.sh" "$@" -quality-level=%s\n' "${CARLA_ROOT}" "${CARLA_QUALITY}" > "${QDIR}/CarlaUE4.sh"
    chmod +x "${QDIR}/CarlaUE4.sh"
    export CARLA_ROOT="${QDIR}"
    [ "${CARLA_QUALITY}" = Low ] && QSUFFIX="_low"
fi

bash "${TOOLS}/b2d_links.sh"
cd "${B2D}" || exit 1

# C4: runs with the Lanelet2 traffic rules get their own tag (_l2, _l2map for TRAFFIC_GEOM=lanelet2)
TSUFFIX=""
case "${B2D_TRAFFIC:-off}" in
    off|0|"") ;;
    lanelet2) TSUFFIX="_l2"; [ "${B2D_TRAFFIC_GEOM:-actor}" = lanelet2 ] && TSUFFIX="_l2map"
              [ -f "${B2D_LANELET2_MAPS:-/workspace/external/lanelet2_maps}/build_summary.json" ] \
                  || { echo "Lanelet2 maps missing (make lanelet2-fetch lanelet2-maps)"; exit 2; } ;;
    *) echo "B2D_TRAFFIC must be off or lanelet2"; exit 2 ;;
esac
TAG="${TAG:-${ALGO}_${CONTROLLER}_${RNAME}${QSUFFIX}${TSUFFIX}}"
OUT="${EVAL_ROOT}/${TAG}"
mkdir -p "${OUT}/save" "${OUT}/logs"

# ---- the same variables upstream run_evaluation.sh exports (agents read some of them) ----
export SCENARIO_RUNNER_ROOT="${B2D}/scenario_runner" LEADERBOARD_ROOT="${B2D}/leaderboard"
export CHALLENGE_TRACK_CODENAME=SENSORS DEBUG_CHALLENGE=0 REPETITIONS=1 RESUME=True
export IS_BENCH2DRIVE=True PLANNER_TYPE=traj GPU_RANK
export ROUTES="${ROUTES_XML}"
export TEAM_AGENT="${LEADERBOARD_ROOT}/team_code/${AGENT}"
export TEAM_CONFIG="${CFG}+${CKPT_DIR}/${CKPT}"
export CHECKPOINT_ENDPOINT="${OUT}/result.json"
export SAVE_PATH="${OUT}/save"
export B2D_CONTROLLER="${CONTROLLER}"
# The agent runs inside the evaluator process -> CUDA sees only MODEL_GPU (as cuda:0).
# CARLA is started by the evaluator with -graphicsadapter=CARLA_GPU (Vulkan ignores CUDA_VISIBLE_DEVICES).
export CUDA_VISIBLE_DEVICES="${MODEL_GPU}"
PORT="${CARLA_PORT:-30000}"; TM_PORT="${TM_PORT:-50000}"
HOST_ARGS=()
[ "${CARLA_EXTERNAL:-0}" = 1 ] && HOST_ARGS=(--host="${CARLA_HOST:-carla-server}")

N_ROUTES=$(grep -c "<route " "${ROUTES_XML}")
done_count() {
    python - "${CHECKPOINT_ENDPOINT}" <<'PY'
import json, sys
try:
    print(len(json.load(open(sys.argv[1]))["_checkpoint"]["records"]))
except Exception:
    print(0)
PY
}
kill_carla() {
    [ "${CARLA_EXTERNAL:-0}" = 1 ] && return 0
    pkill -9 -f "CarlaUE4.*-carla-rpc-port" 2>/dev/null || true
    sleep 3
}

{
    echo "algo=${ALGO} controller=${CONTROLLER} longitudinal=${B2D_LONGITUDINAL:-pid} routes=${ROUTES_XML} (${N_ROUTES})"
    echo "agent=${TEAM_AGENT}"; echo "config=${TEAM_CONFIG}"; echo "zoo=${ZOO_ROOT} carla_external=${CARLA_EXTERNAL:-0} carla_quality=${CARLA_QUALITY:-default(Epic)} pytorch_alloc_conf=${PYTORCH_CUDA_ALLOC_CONF:-default} backbone_chunk=${B2D_BACKBONE_CHUNK:-0}"
    echo "gpus: NVIDIA_VISIBLE_DEVICES=${NVIDIA_VISIBLE_DEVICES:-?} model=${MODEL_GPU} carla=${CARLA_GPU} (container indices)"
    # tracker / traffic settings (C3a, C4): every B2D_TRACK_*, B2D_TRAFFIC*, B2D_LQR_*, B2D_MPC_*, B2D_LANELET2_* set
    echo "settings: $(env | grep -E '^B2D_(TRACK_|TRAFFIC|LQR_|MPC_|LANELET2_|STEER_|MIN_TRACK)' | sort | tr '\n' ' ')"
    (cd "${ZOO_ROOT}" && git rev-parse HEAD 2>/dev/null || true)
} > "${OUT}/run_info.txt"
cat "${OUT}/run_info.txt"

attempt=0
while :; do
    n=$(done_count)
    if [ "${n}" -ge "${N_ROUTES}" ]; then echo "all ${N_ROUTES} routes recorded"; break; fi
    if [ "${attempt}" -ge "${MAX_RESTARTS}" ]; then echo "giving up after ${attempt} attempts (${n}/${N_ROUTES} recorded)"; break; fi
    attempt=$((attempt + 1))
    echo "==== attempt ${attempt}: ${n}/${N_ROUTES} routes recorded"
    kill_carla
    python "${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator.py" \
        --routes="${ROUTES_XML}" --repetitions=1 --track=SENSORS \
        --checkpoint="${CHECKPOINT_ENDPOINT}" --debug-checkpoint="${OUT}/live_results.txt" \
        --agent="${TEAM_AGENT}" --agent-config="${TEAM_CONFIG}" \
        --debug=0 --resume=True --port="${PORT}" --traffic-manager-port="${TM_PORT}" \
        --gpu-rank="${CARLA_GPU}" "${HOST_ARGS[@]}" \
        > >(tee "${OUT}/logs/attempt_${attempt}.log") 2>&1
    # Not "| tee": the CARLA server the evaluator starts inherits that pipe, so when the evaluator
    # dies (e.g. a segfault) tee never sees EOF and this loop hangs instead of restarting (C3).
    # With a process substitution only the evaluator is waited for; kill_carla then frees the pipe.
    rc=$?
    [ "${rc}" -ne 0 ] && echo "==== evaluator exited with ${rc} (attempt ${attempt})"
    kill_carla
done
kill_carla

python "${TOOLS}/summarize_closedloop.py" --result "${CHECKPOINT_ENDPOINT}" \
    --routes "${ROUTES_XML}" --save-dir "${SAVE_PATH}" --bench2drive "${B2D}" \
    --out "${OUT}/summary.json" --tag "${TAG}"
