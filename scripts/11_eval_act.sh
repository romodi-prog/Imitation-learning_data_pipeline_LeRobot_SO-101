#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -f "${SCRIPT_DIR}/_common.sh" ]]; then
  # shellcheck source=/dev/null
  source "${SCRIPT_DIR}/_common.sh"
fi

CHECKPOINT="${CHECKPOINT:-outputs/act_bag_clip_bowl/act_best.pt}"
EVAL_CONFIG="${EVAL_CONFIG:-config/eval/bag_clip_in_bowl.yaml}"
OUT_DIR="${OUT_DIR:-outputs/eval_act}"
ZMQ_HOST="${ZMQ_HOST:-192.168.2.2}"
ZMQ_PORT="${ZMQ_PORT:-5555}"
FPS="${FPS:-50}"

# Closed-loop receding-horizon settings:
# Predict 50 steps (1.0s lookahead at 50 Hz) but re-query every 12 steps (0.24s)
# so contact shifts at the bag clip are corrected closed-loop.
CHUNK_SIZE="${CHUNK_SIZE:-50}"
N_ACTION_STEPS="${N_ACTION_STEPS:-12}"
GRIPPER_SNAP_THRESHOLD="${GRIPPER_SNAP_THRESHOLD:-0.20}"
# Optional: set TEMPORAL_ENSEMBLE_COEFF=0.01 to query every step with exponential weighting
TEMPORAL_ENSEMBLE_COEFF="${TEMPORAL_ENSEMBLE_COEFF:-}"

EXTRA_ARGS=()
if [[ -n "${TEMPORAL_ENSEMBLE_COEFF}" ]]; then
  EXTRA_ARGS+=(--temporal-ensemble-coeff "${TEMPORAL_ENSEMBLE_COEFF}" --n-action-steps 1)
else
  EXTRA_ARGS+=(--n-action-steps "${N_ACTION_STEPS}")
fi

python -m so101.eval \
  --policy act \
  --checkpoint "${CHECKPOINT}" \
  --eval-config "${EVAL_CONFIG}" \
  --output-dir "${OUT_DIR}" \
  --zmq-host "${ZMQ_HOST}" \
  --zmq-port "${ZMQ_PORT}" \
  --fps "${FPS}" \
  --chunk-size "${CHUNK_SIZE}" \
  --gripper-snap-threshold "${GRIPPER_SNAP_THRESHOLD}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
