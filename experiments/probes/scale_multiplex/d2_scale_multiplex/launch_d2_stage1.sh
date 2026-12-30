#!/usr/bin/env bash
# =============================================================================
# D2 Stage 1 -- forward-only probes (Step 0, A, B, B confirmation, B-amend, C)
#
# Protocol : docs/scale_multiplex/d2/stage1/03a_protocol.md
# Settings : docs/scale_multiplex/d2/stage1/03b_step0_probe_a_settings.md (Step 0/A),
#            docs/scale_multiplex/d2/stage1/03c_probe_b_g2_settings.md (Probe B),
#            docs/scale_multiplex/d2/stage1/03d_probe_b_confirm_settings.md (confirmation),
#            docs/scale_multiplex/d2/stage1/03e_probe_b_amend_settings.md (Probe B-amend),
#            docs/scale_multiplex/d2/stage1/03f_probe_c_settings.md (Probe C)
#
# Usage (repository root, one free GPU required):
#   STEP=step0  GPU=0 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh
#   STEP=probe_a GPU=0 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh
#   STEP=probe_b_g2 GPU=0 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh
#   STEP=probe_b_confirm GPU=0 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh
#   STEP=probe_b_amend GPU=0 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh
#   STEP=probe_c GPU=0 bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage1.sh
#
# Step 0 must finish with "PARITY: PASS" before Probe A / Probe B / confirmation / B-amend /
# Probe C is allowed to run.
# Outputs: results/temporal/scale_multiplex/D2/stage1/<step>/
# Logs:    results/temporal/scale_multiplex/D2/stage1/logs/<step>.log
#
# Environment overrides:
#   REPO, PY, STEP=step0|probe_a|probe_b_g2|probe_b_confirm|probe_b_amend|probe_c, GPU, MIN_FREE_MIB,
#   ANCHOR, ANCHOR_SHA, EQDP, FULL1, PILOT, OUT_ROOT, OVERWRITE=0|1
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
STEP="${STEP:-step0}"
GPU="${GPU:-0}"
MIN_FREE_MIB="${MIN_FREE_MIB:-22000}"
OVERWRITE="${OVERWRITE:-0}"

ANCHOR="${ANCHOR:-$REPO/results/temporal/scale_multiplex/D3a_strict/d3as_const_s2024/round250/_unit.npy}"
ANCHOR_SHA="${ANCHOR_SHA:-47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2}"
EQDP="${EQDP:-$REPO/results/temporal/distance/deeppruner_vkitti2_scene18_clone_frame296_id5_EQUALIZED}"
FULL1="${FULL1:-$REPO/results/temporal/bandwidth/deeppruner_FULL_seed1}"
PILOT="${PILOT:-$REPO/results/temporal/scale_multiplex/D2/pilot/lr0.01_g1/round020/_unit.npy}"
OUT_ROOT="${OUT_ROOT:-$REPO/results/temporal/scale_multiplex/D2/stage1}"

CFG="$REPO/src/config/temporal/deeppruner.py"
ENTRY="$REPO/experiments/probes/scale_multiplex/d2_scale_multiplex/d2_stage1_probe.py"
CKPT="$REPO/src/model/_checkpoints/DeepPruner-best-kitti.tar"
MASK="$REPO/assets/masks/scene18_frame296_som_id5_mask.jpg.png"
DATA="${DATA:-/data3/luqi/yxing/dataset/Virtual_KITTI2}"

log() { printf '==> %s\n' "$*"; }
die() { printf '!! %s\n' "$*" >&2; exit 1; }

case "$STEP" in
  step0|probe_a|probe_b_g2|probe_b_confirm|probe_b_amend|probe_c) ;;
  *) die "STEP must be step0, probe_a, probe_b_g2, probe_b_confirm, probe_b_amend or probe_c, got '$STEP'" ;;
esac
case "$OUT_ROOT" in
  ''|'/') die "refusing unsafe OUT_ROOT='$OUT_ROOT'" ;;
esac

cd "$REPO"
[ -f "$ANCHOR" ] || die "anchor missing: $ANCHOR"
[ -f "$CFG" ] && [ -f "$ENTRY" ] && [ -f "$CKPT" ] && [ -f "$MASK" ] && [ -d "$DATA" ] \
  || die "missing code/checkpoint/mask/dataset path"
[ -f "$EQDP/round200/_unit.npy" ] || [ -f "$EQDP/round200/_unit.jpg" ] \
  || die "EQDP round200 unit missing under $EQDP"
[ -f "$FULL1/round300/_unit.npy" ] || [ -f "$FULL1/round300/_unit.jpg" ] \
  || die "FULL1 round300 unit missing under $FULL1"
if [ "$STEP" = "step0" ]; then
  [ -f "$PILOT" ] || die "pilot reference missing: $PILOT (needed for Step 0 parity)"
fi

RUN_DIR="$OUT_ROOT/$STEP"
if [ "$STEP" != "step0" ]; then
  [ -f "$OUT_ROOT/step0/check.txt" ] \
    || die "Step 0 has not run: missing $OUT_ROOT/step0/check.txt; run STEP=step0 first"
  grep -q '^PARITY: PASS$' "$OUT_ROOT/step0/check.txt" \
    || die "Step 0 parity did not pass; refusing $STEP (see $OUT_ROOT/step0/check.txt)"
fi

if [ -e "$RUN_DIR" ]; then
  if [ "$OVERWRITE" = "1" ]; then
    log "OVERWRITE=1: removing old $RUN_DIR"
    rm -rf "$RUN_DIR"
  else
    die "output exists: $RUN_DIR (set OVERWRITE=1 to replace it)"
  fi
fi
mkdir -p "$OUT_ROOT/logs"
LOGF="$OUT_ROOT/logs/${STEP}.log"

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' ' | head -1
}
fr="$(free_mib "$GPU" || true)"
case "$fr" in ''|*[!0-9]*) die "cannot read memory.free for GPU $GPU" ;; esac
log "GPU $GPU memory.free=${fr} MiB (need >= ${MIN_FREE_MIB} MiB)"
[ "$fr" -ge "$MIN_FREE_MIB" ] || die "GPU $GPU free=${fr} MiB < ${MIN_FREE_MIB} MiB; free it or set GPU/MIN_FREE_MIB"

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

# D2 config overrides (must match the frozen Stage 1 settings).
COMMON=(
  "exp.gpu=0"
  "exp.deterministic=true"
  "exp.strict_deterministic=true"
  "exp.equalize_frames=true"
  "exp.min_cell_board_px=0.0"
  "exp.far_rounds=0"
  "exp.lr_schedule=const"
  "patch.size=128,181"
  "patch.unit_size=32,45"
  "patch.init_noise=0.0"
  "model.loss.period_k=1"
  "deploy.train_frames=270,306"
  "deploy.holdout_frames=277,280,291,294"
  "deploy.set_cuts=285,300"
  "deploy.area_samples=4"
)

log "Stage 1 step=$STEP -> $RUN_DIR"
log "log: $LOGF"
set +e
"${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ENTRY" \
  --step "$STEP" \
  --cfg "$CFG" \
  --anchor "$ANCHOR" --anchor-sha256 "$ANCHOR_SHA" \
  --eqdp "$EQDP" --full1 "$FULL1" \
  --pilot "$PILOT" \
  --outdir "$OUT_ROOT" --name "$STEP" \
  --area-samples 4 \
  --set "${COMMON[@]}" >"$LOGF" 2>&1
RC=$?
set -e
if [ "$RC" -ne 0 ]; then
  echo "!! Stage 1 $STEP failed (rc=$RC); tail of $LOGF:" >&2
  tail -100 "$LOGF" >&2
  exit "$RC"
fi
if grep -q "Traceback" "$LOGF"; then
  echo "!! traceback in $LOGF" >&2
  tail -100 "$LOGF" >&2
  exit 1
fi
if [ ! -f "$RUN_DIR/check.txt" ]; then
  echo "!! missing $RUN_DIR/check.txt" >&2
  tail -100 "$LOGF" >&2
  exit 1
fi
if [ "$STEP" = "step0" ]; then
  grep -q '^PARITY: PASS$' "$RUN_DIR/check.txt" \
    || { echo "!! Step 0 parity failed; see $RUN_DIR/check.txt" >&2; exit 1; }
else
  grep -q '^TECHNICAL: PASS$' "$RUN_DIR/check.txt" \
    || { echo "!! $STEP technical checks failed; see $RUN_DIR/check.txt" >&2; exit 1; }
fi
log "Stage 1 $STEP complete: $RUN_DIR"
log "artifacts: $(find "$RUN_DIR" -maxdepth 1 -type f -printf '%f ' 2>/dev/null || true)"
log "last lines of $RUN_DIR/check.txt:"
tail -8 "$RUN_DIR/check.txt"
