#!/usr/bin/env bash
# =============================================================================
# D2 Stage 0 — forward-only high-legibility audit + K-tone tests
#
# Protocol: docs/scale_multiplex/d2/legibility_stage0_route1_protocol.md (v1)
#
# What it does
#   1. CPU prepare: B0/H/P + B0-G0-K2/K3 + H-B1-K2/K3 units, clarity audit,
#      contact sheets; no training.
#   2. GPU eval: N shards in parallel, one GPU per shard (round-robin over the
#      8 conditions), area4 + five-seed CRN, 37 frames 270..306.
#   3. CPU report: merge shard CSVs, summaries, Stage 0 report/verdicts.
#
# Two idle GPUs (example; replace IDs with the idle ones):
#   GPUS="3 5" bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_stage0.sh
#
# Optional staged use:
#   bash .../launch_d2_stage0.sh --prepare-only
#   GPUS="3 5" bash .../launch_d2_stage0.sh --eval-only
#   bash .../launch_d2_stage0.sh --report-only
#
# Environment overrides:
#   REPO, PY, DATA, GPUS, OUT_ROOT, ANCHOR, ANCHOR_SHA, H_RUN, P_RUN, MIN_FREE_MIB
#   H_R040, H_R060, P_R060, SEEDS, AREA_SAMPLES
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
DATA="${DATA:-/data3/luqi/yxing/dataset/Virtual_KITTI2}"
OUT_ROOT="${OUT_ROOT:-$REPO/results/temporal/scale_multiplex/D2/legibility_stage0}"
ANCHOR="${ANCHOR:-$REPO/results/temporal/scale_multiplex/D3a_strict/d3as_const_s2024/round250/_unit.npy}"
# Use ``-`` (not ``:-``) so an explicitly empty ANCHOR_SHA can disable the
# report-copy SHA check when testing on a local B0_zero.npy copy.
ANCHOR_SHA="${ANCHOR_SHA-47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2}"
H_RUN="${H_RUN:-$REPO/results/temporal/scale_multiplex/D2/oldlogic/oldlogic_H_hinge}"
P_RUN="${P_RUN:-$REPO/results/temporal/scale_multiplex/D2/oldlogic/oldlogic_P_parent}"
H_R040="${H_R040:-40}"
H_R060="${H_R060:-60}"
P_R060="${P_R060:-60}"
SEEDS="${SEEDS:-0 1 2 3 4}"
AREA_SAMPLES="${AREA_SAMPLES:-4}"
MIN_FREE_MIB="${MIN_FREE_MIB:-20000}"

CFG="$REPO/src/config/temporal/deeppruner.py"
STAGE0_PY="$REPO/experiments/probes/scale_multiplex/d2_scale_multiplex/d2_legibility_stage0.py"
CKPT="$REPO/src/model/_checkpoints/DeepPruner-best-kitti.tar"
MASK="$REPO/assets/masks/scene18_frame296_som_id5_mask.jpg.png"

MODE="all"
case "${1:-}" in
  "") ;;
  --all) MODE="all" ;;
  --prepare|--prepare-only) MODE="prepare" ;;
  --eval|--eval-only) MODE="eval" ;;
  --report|--report-only) MODE="report" ;;
  -h|--help) sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "!! unknown argument: ${1}; use --help" >&2; exit 2 ;;
esac

log() { printf '==> %s\n' "$*"; }
die() { printf '!! %s\n' "$*" >&2; exit 1; }

cd "$REPO"
[ -x "$PY" ] || die "python not executable: $PY"
[ -f "$CFG" ] || die "missing config: $CFG"
[ -f "$STAGE0_PY" ] || die "missing Stage 0 script: $STAGE0_PY"
mkdir -p "$OUT_ROOT" "$OUT_ROOT/logs"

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

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' ' | head -1
}

check_gpu_free() {
  local gpu="$1" fr
  fr="$(free_mib "$gpu" || true)"
  case "$fr" in ''|*[!0-9]*) die "cannot read memory.free for GPU $gpu" ;; esac
  log "GPU $gpu memory.free=${fr} MiB"
  [ "$fr" -ge "$MIN_FREE_MIB" ] || \
    die "GPU $gpu free=${fr} MiB < ${MIN_FREE_MIB} MiB; pick another or set MIN_FREE_MIB"
}

check_inputs() {
  [ -f "$CKPT" ] || die "missing checkpoint: $CKPT"
  [ -f "$MASK" ] || die "missing mask: $MASK"
  [ -d "$DATA" ] || die "missing dataset: $DATA"
  [ -f "$ANCHOR" ] || die "missing anchor: $ANCHOR"
  [ -f "$H_RUN/round$(printf '%03d' "$H_R040")/_unit.npy" ] || die "missing H r$H_R040 in $H_RUN"
  [ -f "$H_RUN/round$(printf '%03d' "$H_R060")/_unit.npy" ] || die "missing H r$H_R060 in $H_RUN"
  [ -f "$P_RUN/round$(printf '%03d' "$P_R060")/_unit.npy" ] || die "missing P r$P_R060 in $P_RUN"
}

prepare_cmd() {
  "${BASE_ENV[@]}" "$PY" "$STAGE0_PY" --mode prepare \
    --anchor "$ANCHOR" --anchor-sha256 "$ANCHOR_SHA" \
    --h-run "$H_RUN" --p-run "$P_RUN" \
    --h-r040 "$H_R040" --h-r060 "$H_R060" --p-r060 "$P_R060" \
    --outdir "$OUT_ROOT" \
    2>&1 | tee "$OUT_ROOT/logs/prepare.log"
}

run_prepare() {
  check_inputs
  log "Stage 0 prepare (CPU, no training): $OUT_ROOT"
  prepare_cmd
}

run_eval() {
  check_inputs
  [ -f "$OUT_ROOT/conditions.json" ] || die "missing $OUT_ROOT/conditions.json; run --prepare-only first"
  [ -n "${GPUS:-}" ] || die "GPUS is empty; set GPUS='<idle1> <idle2>' (e.g. GPUS='3 5')"
  read -r -a GPU_ARR <<< "$GPUS"
  [ "${#GPU_ARR[@]}" -ge 1 ] || die "no GPU ids in GPUS='${GPUS}'"
  local n="${#GPU_ARR[@]}"
  log "Stage 0 eval: ${n} shard(s) on GPUs: ${GPU_ARR[*]}"
  local g
  for g in "${GPU_ARR[@]}"; do check_gpu_free "$g"; done

  local pids=() i
  for i in "${!GPU_ARR[@]}"; do
    local gpu="${GPU_ARR[$i]}"
    local logf="$OUT_ROOT/logs/shard_${i}.log"
    log "launch shard $i/$n on GPU $gpu -> $logf"
    "${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$STAGE0_PY" --mode eval \
      --cfg "$CFG" \
      --set "dataset.root=$DATA" "model.ckpt=$CKPT" "deploy.frame_mask_left=$MASK" \
            "patch.size=128,181" "patch.unit_size=32,45" \
            "deploy.area_samples=$AREA_SAMPLES" "model.loss.period_k=1" \
            "deploy.train_frames=270,306" "deploy.holdout_frames=277,280,291,294" \
            "deploy.set_cuts=285,300" \
      --anchor "$ANCHOR" --anchor-sha256 "$ANCHOR_SHA" \
      --h-run "$H_RUN" --p-run "$P_RUN" \
      --h-r040 "$H_R040" --h-r060 "$H_R060" --p-r060 "$P_R060" \
      --outdir "$OUT_ROOT" --shard-index "$i" --num-shards "$n" \
      --device cuda:0 --seeds $SEEDS --area-samples "$AREA_SAMPLES" \
      >"$logf" 2>&1 &
    pids+=("$!")
  done

  local fail=0
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      fail=1
      echo "!! shard $i failed; tail $OUT_ROOT/logs/shard_${i}.log:" >&2
      tail -30 "$OUT_ROOT/logs/shard_${i}.log" >&2 || true
    fi
  done
  [ "$fail" -eq 0 ] || die "one or more eval shards failed"
  log "Stage 0 eval finished"
}

run_report() {
  [ -f "$OUT_ROOT/conditions.json" ] || die "missing $OUT_ROOT/conditions.json; run --prepare-only first"
  ls "$OUT_ROOT"/shards/shard_*_per_frame.csv >/dev/null 2>&1 || \
    die "missing shard CSVs in $OUT_ROOT/shards; run --eval-only first"
  log "Stage 0 report (CPU): $OUT_ROOT"
  "${BASE_ENV[@]}" "$PY" "$STAGE0_PY" --mode report --outdir "$OUT_ROOT" \
    2>&1 | tee "$OUT_ROOT/logs/report.log"
}

case "$MODE" in
  prepare) run_prepare ;;
  eval)    run_eval ;;
  report)  run_report ;;
  all)
    run_prepare
    run_eval
    run_report
    log "Stage 0 complete"
    log "report:       $OUT_ROOT/stage0_report.txt"
    log "clarity:      $OUT_ROOT/clarity_audit.csv"
    log "contact:      $OUT_ROOT/contact_sheets/"
    log "summary:      $OUT_ROOT/stage0_summary.csv"
    ;;
esac
