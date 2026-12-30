#!/usr/bin/env bash
# =============================================================================
# D2 Step 0 preflight (math/anchor checks + optional 2-round trainer smoke)
#
# D2 v0.1 plan: docs/scale_multiplex/d2/D2_multiscale_decoupling.md
# Anchor: D3a strict d3as_const_s2024 round 250 _unit.npy (default path below).
#
# Usage:
#   # math + anchor/readback/board preflight (CPU; no GPU smoke)
#   bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_preflight.sh
#
#   # also run a 2-round strict D2 trainer smoke on GPU 2
#   RUN_SMOKE=1 GPU=2 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_preflight.sh
#
# Environment overrides:
#   REPO, PY, ANCHOR, OUT, GPU, RUN_SMOKE=0|1, ROUNDS (smoke default 2)
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
GPU="${GPU:-0}"
RUN_SMOKE="${RUN_SMOKE:-0}"
ROUNDS="${ROUNDS:-2}"
ANCHOR="${ANCHOR:-$REPO/results/temporal/scale_multiplex/D3a_strict/d3as_const_s2024/round250/_unit.npy}"
OUT="${OUT:-$REPO/results/temporal/scale_multiplex/D2/preflight}"
CFG="$REPO/src/config/temporal/deeppruner.py"
ENTRY="$REPO/src/opt_video_case_d2.py"
CKPT="$REPO/src/model/_checkpoints/DeepPruner-best-kitti.tar"
MASK="$REPO/assets/masks/scene18_frame296_som_id5_mask.jpg.png"
DATA="${DATA:-/data3/luqi/yxing/dataset/Virtual_KITTI2}"

log() { printf '==> %s\n' "$*"; }
die() { printf '!! %s\n' "$*" >&2; exit 1; }

cd "$REPO"
mkdir -p "$OUT"

[ -f "$ANCHOR" ] || die "anchor missing: $ANCHOR (sync/fetch D3a raw round250 _unit.npy first)"
[ -f "$CFG" ] || die "missing config: $CFG"
[ -f "$ENTRY" ] || die "missing D2 entry: $ENTRY"
[ -f "$CKPT" ] || die "missing checkpoint: $CKPT"
[ -f "$MASK" ] || die "missing mask: $MASK"
[ -d "$DATA" ] || die "missing dataset: $DATA"

# ---------------------------------------------------------------- Step 0a: NumPy math
log "Step 0a: D2 grid/readback self-test"
PYTHONPATH="$REPO/src" "$PY" experiments/probes/scale_multiplex/d2_scale_multiplex/d2_grid_selftest.py \
  2>&1 | tee "$OUT/d2_grid_selftest.log"

# ---------------------------------------------------------------- Step 0b: anchor/board preflight
log "Step 0b: D2 anchor/board preflight"
PYTHONPATH="$REPO/src" "$PY" experiments/probes/scale_multiplex/d2_scale_multiplex/d2_preflight.py \
  --stage g1 --anchor "$ANCHOR" --out "$OUT" \
  2>&1 | tee "$OUT/d2_preflight.log"

# ---------------------------------------------------------------- Step 0c: 2-round strict smoke
if [ "$RUN_SMOKE" = "1" ]; then
  log "Step 0c: ${ROUNDS}-round strict D2 trainer smoke on GPU $GPU"
  SMOKE_DIR="$REPO/results/temporal/scale_multiplex/D2/_preflight/d2_smoke_g1"
  # The D3/D2 trainer appends exp.name to exp.save_dir, so artifacts live in the nested
  # directory $SMOKE_DIR/<exp.name>, not directly in $SMOKE_DIR.
  SMOKE_RUN_DIR="$SMOKE_DIR/d2_smoke_g1"
  LOG_DIR="$REPO/results/temporal/scale_multiplex/D2/_preflight/logs"
  mkdir -p "$LOG_DIR"
  rm -rf "$SMOKE_DIR"; mkdir -p "$SMOKE_DIR"
  LOGF="$LOG_DIR/d2_smoke_g1.log"
  log "smoke output: $SMOKE_RUN_DIR"
  log "smoke log:    $LOGF"
  LAST_ROUND="$(printf '%03d' "$ROUNDS")"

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

  COMMON=(
    "exp.gpu=0"
    "exp.save_dir=$SMOKE_DIR"
    "exp.name=d2_smoke_g1"
    "exp.round=$ROUNDS"
    "exp.n_checkpoint=1"
    "exp.deterministic=true"
    "exp.strict_deterministic=true"
    "exp.equalize_frames=true"
    "exp.min_cell_board_px=0.0"
    "exp.far_rounds=0"
    "exp.lr_schedule=const"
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

  if ! "${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ENTRY" --cfg "$CFG" \
        --set "${COMMON[@]}" >"$LOGF" 2>&1; then
    echo "!! D2 smoke FAILED; tail of $LOGF:" >&2
    tail -80 "$LOGF" >&2
    exit 1
  fi
  grep -q "STRICT deterministic mode: F.grid_sample on CPU" "$LOGF" \
    || { echo "!! strict grid-sample-CPU log missing"; tail -60 "$LOGF"; exit 1; }
  grep -q "D2 stage: g1" "$LOGF" \
    || { echo "!! D2 stage log missing"; tail -60 "$LOGF"; exit 1; }
  grep -q "Round ${LAST_ROUND} completed" "$LOGF" \
    || { echo "!! round ${ROUNDS} did not complete"; tail -80 "$LOGF"; exit 1; }
  if grep -q "Traceback" "$LOGF"; then echo "!! traceback in D2 smoke"; tail -80 "$LOGF"; exit 1; fi
  [ -f "$SMOKE_RUN_DIR/round${LAST_ROUND}/_unit.npy" ] || { echo "!! missing round${LAST_ROUND}/_unit.npy in $SMOKE_RUN_DIR"; exit 1; }
  [ -f "$SMOKE_RUN_DIR/round${LAST_ROUND}/_b1.npy" ] || { echo "!! missing round${LAST_ROUND}/_b1.npy in $SMOKE_RUN_DIR"; exit 1; }
  [ -f "$SMOKE_RUN_DIR/round${LAST_ROUND}/_detail.npy" ] || { echo "!! missing round${LAST_ROUND}/_detail.npy in $SMOKE_RUN_DIR"; exit 1; }
  [ -f "$SMOKE_RUN_DIR/round${LAST_ROUND}/_readback.txt" ] || { echo "!! missing round${LAST_ROUND}/_readback.txt in $SMOKE_RUN_DIR"; exit 1; }
  log "Step 0c smoke OK: $(grep -E 'C1_B1_minus_B0|C2_B2_minus_B1|C1C2_B2_minus_B0' "$SMOKE_RUN_DIR/round${LAST_ROUND}/_readback.txt" | tr '\n' ' ')"
fi

log "D2 preflight complete. Outputs: $OUT"
