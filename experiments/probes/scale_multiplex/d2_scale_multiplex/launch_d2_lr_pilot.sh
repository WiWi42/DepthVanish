#!/usr/bin/env bash
# =============================================================================
# D2 Step 1 -- learning-rate stability pilot (after smoke showed lr=0.1 instability)
#
# The 2-round smoke at lr=0.1 ran mechanically, but after one Adam step the board
# lost far attack (round2 far coverage .4375 vs anchor 1.0).  Before the 300-round
# D2-A run, test a small LR ladder on the frozen anchor with the same G1 hierarchy.
#
# Default: 20 rounds, checkpoints every 2 rounds, LRs 0.01 / 0.02 / 0.05.
# Outputs: results/temporal/scale_multiplex/D2/pilot/lr<lr>_g1/ (one run directory per LR)
#
# Usage:
#   bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_lr_pilot.sh 0 1 2
#   GPUS="2 4 5" ROUNDS=20 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_lr_pilot.sh
#
# Environment:
#   REPO, PY, ANCHOR, GPUS, LRS ("0.01 0.02 0.05"), ROUNDS, MIN_FREE_MIB
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
ROUNDS="${ROUNDS:-20}"
LRS_STR="${LRS:-0.01 0.02 0.05}"
ANCHOR="${ANCHOR:-$REPO/results/temporal/scale_multiplex/D3a_strict/d3as_const_s2024/round250/_unit.npy}"
OUT_ROOT="${OUT_ROOT:-$REPO/results/temporal/scale_multiplex/D2/pilot}"
CFG="$REPO/src/config/temporal/deeppruner.py"
ENTRY="$REPO/src/opt_video_case_d2.py"
CKPT="$REPO/src/model/_checkpoints/DeepPruner-best-kitti.tar"
MASK="$REPO/assets/masks/scene18_frame296_som_id5_mask.jpg.png"
DATA="${DATA:-/data3/luqi/yxing/dataset/Virtual_KITTI2}"
MIN_FREE_MIB="${MIN_FREE_MIB:-22000}"

log() { printf '==> %s\n' "$*"; }
die() { printf '!! %s\n' "$*" >&2; exit 1; }

if [ $# -ge 1 ]; then
  GPUS=("$@")
else
  # shellcheck disable=SC2206
  GPUS=(${GPUS:-0 1 2})
fi
# shellcheck disable=SC2206
LRS=($LRS_STR)
[ "${#GPUS[@]}" -ge "${#LRS[@]}" ] || die "need at least ${#LRS[@]} GPUs for LRs: $LRS_STR"

cd "$REPO"
[ -f "$ANCHOR" ] || die "anchor missing: $ANCHOR"
[ -f "$CFG" ] && [ -f "$ENTRY" ] && [ -f "$CKPT" ] && [ -f "$MASK" ] && [ -d "$DATA" ] \
  || die "missing code/checkpoint/mask/dataset path"
mkdir -p "$OUT_ROOT/logs"

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' ' | head -1
}
for i in "${!LRS[@]}"; do
  g="${GPUS[$i]}"
  fr="$(free_mib "$g" || true)"
  case "$fr" in ''|*[!0-9]*) die "cannot read memory.free for GPU $g" ;; esac
  log "GPU $g memory.free=${fr} MiB (LR ${LRS[$i]})"
  [ "$fr" -ge "$MIN_FREE_MIB" ] || die "GPU $g free=${fr} MiB < ${MIN_FREE_MIB} MiB; free it or pass other GPUs"
done

BASE_ENV=(
  env -u PYTORCH_CUDA_ALLOC_CONF
  CUBLAS_WORKSPACE_CONFIG=:4096:8
  PYTHONHASHSEED=0
  OMP_NUM_THREADS=1
  MKL_NUM_THREADS=1
  OPENBLAS_NUM_THREADS=1
  NUMEXPR_NUM_THREADS=1
  DPA_STRICT_GRID_SAMPLE_CPU=1
  DPA_RENDER_EMPTY_CACHE=0
  PYTHONPATH="$REPO/src"
  PYTHONUNBUFFERED=1
)
LAST_ROUND="$(printf '%03d' "$ROUNDS")"
PIDS=()
NAMES=()
LAST_DIRS=()

for i in "${!LRS[@]}"; do
  lr="${LRS[$i]}"
  gpu="${GPUS[$i]}"
  name="lr${lr}_g1"
  logf="$OUT_ROOT/logs/${name}.log"
  rm -rf "$OUT_ROOT/$name"; mkdir -p "$OUT_ROOT/logs"
  log "launch $name (LR=$lr, GPU=$gpu, rounds=$ROUNDS)"
  COMMON=(
    "exp.gpu=0"
    "exp.save_dir=$OUT_ROOT"
    "exp.name=$name"
    "exp.round=$ROUNDS"
    "exp.n_checkpoint=2"
    "exp.deterministic=true"
    "exp.strict_deterministic=true"
    "exp.equalize_frames=true"
    "exp.min_cell_board_px=0.0"
    "exp.far_rounds=0"
    "exp.lr_schedule=const"
    "optimizer.lr=$lr"
    "exp.d2_stage=g1"
    "exp.d2_anchor=$ANCHOR"
    "patch.size=128,181"
    "patch.unit_size=32,45"
    "patch.init_noise=0.0"
    "model.loss.period_k=1"
    "deploy.train_frames=270,306"
    "deploy.holdout_frames=277,280,291,294"
    "deploy.set_cuts=285,300"
    "deploy.area_samples=4"
  )
  "${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ENTRY" --cfg "$CFG" \
    --set "${COMMON[@]}" >"$logf" 2>&1 &
  PIDS+=("$!")
  NAMES+=("$name")
  LAST_DIRS+=("$OUT_ROOT/$name")
done

FAIL=0
for i in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$i]}"; then
    echo "!! pilot run ${NAMES[$i]} failed; tail of log:" >&2
    tail -60 "$OUT_ROOT/logs/${NAMES[$i]}.log" >&2
    FAIL=1
    continue
  fi
  logf="$OUT_ROOT/logs/${NAMES[$i]}.log"
  if grep -q "Traceback" "$logf"; then echo "!! traceback in ${NAMES[$i]}" >&2; FAIL=1; fi
  if ! grep -q "Round ${LAST_ROUND} completed" "$logf"; then
    echo "!! ${NAMES[$i]} did not complete round ${ROUNDS}" >&2; FAIL=1
  fi
  if [ ! -f "${LAST_DIRS[$i]}/round${LAST_ROUND}/_unit.npy" ]; then
    echo "!! missing ${LAST_DIRS[$i]}/round${LAST_ROUND}/_unit.npy" >&2; FAIL=1
  fi
  log "${NAMES[$i]}: ${LAST_DIRS[$i]}"
done
[ "$FAIL" = "0" ] || die "one or more D2 LR pilot runs failed"
log "D2 LR pilot complete; outputs under $OUT_ROOT"
