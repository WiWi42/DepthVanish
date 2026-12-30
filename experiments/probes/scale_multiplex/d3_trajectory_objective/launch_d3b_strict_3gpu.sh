#!/usr/bin/env bash
# =============================================================================
# D3b -- strict, onset-aware delayed-cosine schedule screen (3-/4-GPU launcher)
#
# D3a (strict) showed:
#   * const   : first sustained far onset at r140 (seed2024) / r220 (seed4)
#   * deficit : first sustained far onset at r130 (seed2024) / r150 (seed4)
# D3a selected checkpoints were still oscillating in the 200-300 range.
#
# D3b tests the one remaining schedule lever: keep lr = 0.1 through each run's
# D3a onset, then cosine-decay 0.1 -> 0.01 to round 300.  Onset is the first
# checkpoint of two consecutive checkpoints with far coverage@0.3 >= 0.75 on the
# same-seed D3a baseline -> per-seed start values below.
#
# Arms (2 objectives x 2 seeds = 4 runs):
#   d3b_const_s2024   : const  + delayed cosine, decay start r140
#   d3b_const_s4      : const  + delayed cosine, decay start r220
#   d3b_deficit_s2024 : deficit + delayed cosine, decay start r130
#   d3b_deficit_s4    : deficit + delayed cosine, decay start r150
#
# Same B1 base as D3a (N=4, unit 32x45, leaf 8x9, period_k=1, area4,
# all-frame, 300 rounds, strict+gridcpu, equalisation ON, empty-cache off).
# The same-seed D3a constant runs are the baselines; do not rerun them.
#
# Usage:
#   bash experiments/probes/scale_multiplex/d3_trajectory_objective/launch_d3b_strict_3gpu.sh 0 1 6 all
#   bash experiments/probes/scale_multiplex/d3_trajectory_objective/launch_d3b_strict_3gpu.sh 2 4 5 7 all
#   bash experiments/probes/scale_multiplex/d3_trajectory_objective/launch_d3b_strict_3gpu.sh 2 4 5 7 preflight
#
# `all` = 4-arm preflight + delayed-lr smoke test.  With 3 GPUs it runs wave 1
# (3 runs) then wave 2 (1 run); with a 4th GPU it runs all four arms in one
# wave.  Completed runs are skipped on re-run; incomplete runs are moved to
# _incomplete/ before restarting.
#
# Outputs: results/temporal/scale_multiplex/D3b_strict/<run>/
# Logs   : results/temporal/scale_multiplex/D3b_strict/logs/
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
SAVE="results/temporal/scale_multiplex/D3b_strict"
ROUNDS="${ROUNDS:-300}"
MIN_FREE_MIB="${MIN_FREE_MIB:-22000}"
MIN_DISK_MB="${MIN_DISK_MB:-6000}"
DATA="${DATA:-/data3/luqi/yxing/dataset/Virtual_KITTI2/Scene18/clone}"
BASE_SAVE="results/temporal/scale_multiplex/D3a_strict"

JOB_NAMES=(d3b_const_s2024 d3b_const_s4 d3b_deficit_s2024 d3b_deficit_s4)
JOB_SEEDS=(2024 4 2024 4)
JOB_STARTS=(140 220 130 150)
DEFICIT_EXTRA="exp.coverage_weight=1.0 exp.coverage_tau_far=0.30 exp.coverage_tau_mid=0.50 exp.coverage_tau_near=0.60 exp.coverage_lambda=2.0 exp.coverage_wmax=3.0"
JOB_EXTRAS=("" "" "$DEFICIT_EXTRA" "$DEFICIT_EXTRA")

usage() {
  cat <<'MSG'
usage:
  bash experiments/probes/scale_multiplex/d3_trajectory_objective/launch_d3b_strict_3gpu.sh <gpuA> <gpuB> <gpuC> [mode]
  bash experiments/probes/scale_multiplex/d3_trajectory_objective/launch_d3b_strict_3gpu.sh <gpuA> <gpuB> <gpuC> <gpuD> [mode]

modes:
  all        preflight + LR smoke -> wave 1 (3 runs) -> wave 2 (1 run)  [default]
  preflight  4-arm preflight + delayed-LR smoke only

notes:
  * with 4 GPU ids all four runs launch together (no second wave)
  * baselines are the same-seed D3a constant-lr runs under results/.../D3a_strict
  * decay starts: const 140/220 (seed2024/4); deficit 130/150 (seed2024/4)
MSG
}

log() { printf '%s\n' "==> $*"; }
die() { printf '!! %s\n' "$*" >&2; exit 1; }

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then usage; exit 0; fi
if [ $# -lt 3 ]; then usage >&2; exit 1; fi
GPU_A="$1"; GPU_B="$2"; GPU_C="$3"; GPU_D=""; MODE="all"
if [ $# -eq 4 ]; then
  case "$4" in
    all|preflight) MODE="$4" ;;
    *[!0-9]*|'') usage >&2; die "invalid fourth argument: $4" ;;
    *) GPU_D="$4" ;;
  esac
elif [ $# -eq 5 ]; then
  GPU_D="$4"; MODE="$5"
else
  usage >&2; die "too many arguments"
fi
case "$MODE" in
  all|preflight) ;;
  *) usage >&2; die "unknown mode: $MODE" ;;
esac

cd "$REPO"
mkdir -p "$SAVE/logs" "$SAVE/_preflight" "$SAVE/_incomplete"
SAVE_ABS="$(cd "$SAVE" && pwd -P)"
LOG_DIR="$SAVE_ABS/logs"
PRE_ABS="$SAVE_ABS/_preflight"

CFG="$REPO/src/config/temporal/deeppruner.py"
ENTRY="$REPO/src/opt_video_case_d3.py"
CKPT="$REPO/src/model/_checkpoints/DeepPruner-best-kitti.tar"
MASK="$REPO/assets/masks/scene18_frame296_som_id5_mask.jpg.png"
BASE_ABS="$REPO/$BASE_SAVE"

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
  "exp.save_dir=$SAVE_ABS"
  "exp.round=$ROUNDS"
  "exp.deterministic=true"
  "exp.strict_deterministic=true"
  "exp.equalize_frames=true"
  "exp.min_cell_board_px=4.0"
  "exp.far_rounds=0"
  "exp.lr_schedule=delayed_cosine"
  "patch.size=128,181"
  "patch.unit_size=32,45"
  "patch.leaf_size=8,9"
  "patch.init_noise=0.02"
  "model.loss.period_k=1"
  "deploy.train_frames=270,306"
  "deploy.holdout_frames=277,280,291,294"
  "deploy.set_cuts=285,300"
  "deploy.area_samples=4"
)

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' ' | head -1
}

check_setup() {
  local br gitrev f dfree i
  br="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
  gitrev="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  log "repo=$REPO  branch=$br  git=$gitrev  rounds=$ROUNDS"
  [ "$br" = "main" ] || die "must be on main; switch to main and pull first"
  if ! git diff --quiet -- src/opt_video_case_d3.py src/config/temporal/deeppruner.py src/utils/deploy.py; then
    die "uncommitted edits in the D3/config/deploy source; commit or restore them before a strict run"
  fi
  for f in "$PY" "$CFG" "$ENTRY" "$CKPT" "$MASK" \
           "$REPO/src/model/DeepPruner/deeppruner/models/deeppruner.py"; do
    [ -e "$f" ] || die "missing required path: $f"
  done
  [ -d "$DATA" ] || die "missing dataset: $DATA"
  [ -d "$BASE_ABS" ] || die "missing D3a baseline dir: $BASE_ABS"
  for i in 0 1 2 3; do
    [ -f "$BASE_ABS/${JOB_NAMES[$i]/d3b_/d3as_}/effect.csv" ] || \
      die "missing D3a baseline effect.csv for ${JOB_NAMES[$i]}"
    [ "${JOB_STARTS[$i]}" -lt "$ROUNDS" ] || die "JOB_STARTS[$i]=${JOB_STARTS[$i]} must be < ROUNDS=$ROUNDS"
  done
  grep -q "strict_deterministic" "$CFG" || die "config has no strict_deterministic key"
  grep -q "DPA_STRICT_GRID_SAMPLE_CPU" "$ENTRY" || die "D3 fork has no CPU grid_sample strict path"
  grep -q "DPA_RENDER_EMPTY_CACHE" "$REPO/src/utils/deploy.py" || die "deploy has no DPA_RENDER_EMPTY_CACHE switch"
  grep -q "delayed_cosine" "$ENTRY" || die "D3 fork has no delayed_cosine schedule"
  grep -q "lr_decay_start" "$CFG" || die "config has no lr_decay_start key"
  dfree="$(df -Pm "$SAVE_ABS" 2>/dev/null | awk 'NR==2 {print $4}' || true)"
  case "$dfree" in ''|*[!0-9]*) die "cannot determine free disk for $SAVE_ABS" ;; esac
  [ "$dfree" -ge "$MIN_DISK_MB" ] || die "insufficient disk: ${dfree} MiB < ${MIN_DISK_MB} MiB"
  log "disk_free=${dfree} MiB"
}

check_gpus() {
  local g fr
  local gpus=("$GPU_A" "$GPU_B" "$GPU_C")
  [ "$GPU_A" != "$GPU_B" ] && [ "$GPU_A" != "$GPU_C" ] && [ "$GPU_B" != "$GPU_C" ] \
    || die "the three GPU ids must be distinct (got $GPU_A $GPU_B $GPU_C)"
  if [ -n "$GPU_D" ]; then
    [ "$GPU_D" != "$GPU_A" ] && [ "$GPU_D" != "$GPU_B" ] && [ "$GPU_D" != "$GPU_C" ] \
      || die "the four GPU ids must be distinct (got $GPU_A $GPU_B $GPU_C $GPU_D)"
  fi
  [ -n "$GPU_D" ] && gpus+=("$GPU_D")
  for g in "${gpus[@]}"; do
    fr="$(free_mib "$g" || true)"
    case "$fr" in ''|*[!0-9]*) die "cannot read memory.free for GPU $g" ;; esac
    log "GPU $g memory.free=${fr} MiB"
    [ "$fr" -ge "$MIN_FREE_MIB" ] || die "GPU $g free=${fr} MiB < ${MIN_FREE_MIB} MiB; free it or pass another GPU trio"
  done
}

# ---------------------------------------------------------------- preflight
preflight_one() {
  local i="$1" name seed start extra logf
  name="preflight_${JOB_NAMES[$i]}"
  seed="${JOB_SEEDS[$i]}"
  start="${JOB_STARTS[$i]}"
  extra="${JOB_EXTRAS[$i]}"
  logf="$LOG_DIR/${name}.log"
  rm -rf "$PRE_ABS/$name"; mkdir -p "$PRE_ABS/$name"
  log "preflight ${JOB_NAMES[$i]} (2 rounds, seed=$seed, lr_decay_start=$start, GPU $GPU_A)"
  # shellcheck disable=SC2086
  if ! "${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES="$GPU_A" "$PY" "$ENTRY" --cfg "$CFG" \
        --set "${COMMON[@]}" $extra "patch.init_seed=$seed" \
              "exp.lr_decay_start=$start" "exp.save_dir=$PRE_ABS" "exp.name=$name" \
              exp.round=2 exp.n_checkpoint=1 >"$logf" 2>&1; then
    echo "!! preflight FAILED for ${JOB_NAMES[$i]}; tail of $logf:"; tail -50 "$logf"; return 1
  fi
  grep -q "STRICT deterministic mode: F.grid_sample on CPU" "$logf" \
    || { echo "!! strict grid-sample-CPU log missing"; return 1; }
  grep -q "Unit size: (32, 45), Board size: (128, 181)" "$logf" \
    || { echo "!! unexpected geometry"; return 1; }
  grep -q "D1 LEGALITY: leaf (8, 9) -> cells 4x5" "$logf" \
    || { echo "!! legality log missing"; return 1; }
  grep -q "D3 LR SCHEDULE: delayed_cosine" "$logf" \
    || { echo "!! delayed_cosine schedule log missing"; return 1; }
  grep -q "through round ${start}" "$logf" \
    || { echo "!! lr_decay_start=${start} not found in schedule log"; return 1; }
  grep -q "Per-frame gradient EQUALIZATION enabled" "$logf" \
    || { echo "!! equalisation-on log missing"; return 1; }
  if [ "$i" = "2" ] || [ "$i" = "3" ]; then
    grep -q "D3 COVERAGE WEIGHTS" "$logf" \
      || { echo "!! coverage-weight log missing for deficit arm"; return 1; }
  fi
  grep -q "Round 002 completed" "$logf" \
    || { echo "!! round 2 did not complete for ${JOB_NAMES[$i]}"; tail -40 "$logf"; return 1; }
  if grep -q "Traceback" "$logf"; then echo "!! traceback in preflight"; tail -40 "$logf"; return 1; fi
  log "preflight OK: ${JOB_NAMES[$i]}"
  rm -rf "$PRE_ABS/$name"
}

preflight_all() {
  local i
  for i in 0 1 2 3; do preflight_one "$i" || return 1; done
}

schedule_smoke() {
  # Exercise the actual delayed-cosine path before paying for 300-round runs.
  # 4 rounds, decay start 2 => expected lr sequence 0.1, 0.1, 0.055, 0.01.
  local name="preflight_lr_smoke" logf="$LOG_DIR/preflight_lr_smoke.log"
  log "D3b schedule smoke: 4 rounds, decay_start=2 (expect lr 0.1,0.1,0.055,0.01)"
  rm -rf "$PRE_ABS/$name"; mkdir -p "$PRE_ABS/$name"
  if ! "${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES="$GPU_A" "$PY" "$ENTRY" --cfg "$CFG" \
        --set "${COMMON[@]}" patch.init_seed=2024 "exp.save_dir=$PRE_ABS" "exp.name=$name" \
              exp.round=4 exp.n_checkpoint=1 exp.lr_decay_start=2 >"$logf" 2>&1; then
    echo "!! schedule smoke FAILED; tail of $logf:"; tail -50 "$logf"; return 1
  fi
  grep -q "Round 004 completed" "$logf" \
    || { echo "!! schedule smoke did not complete 4 rounds"; tail -40 "$logf"; return 1; }
  "$PY" - "$logf" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
vals = [float(x) for x in re.findall(r"D3 lr=([0-9.eE+-]+) \(delayed_cosine\)", text)]
expected = [0.1, 0.1, 0.055, 0.01]
print("    smoke lr sequence:", vals)
if len(vals) != 4 or any(abs(a - b) > 1e-9 for a, b in zip(vals, expected)):
    print("!! unexpected delayed-lr sequence; expected", expected)
    sys.exit(1)
PY
  log "schedule smoke OK"
  rm -rf "$PRE_ABS/$name"
}

# ---------------------------------------------------------------- runs
LAST_PID=""

run_job() {
  local i="$1" gpu="$2"
  local name="${JOB_NAMES[$i]}" seed="${JOB_SEEDS[$i]}" start="${JOB_STARTS[$i]}" extra="${JOB_EXTRAS[$i]}"
  local run_dir="$SAVE_ABS/$name" logf="$LOG_DIR/${name}.log" stamp
  LAST_PID=""

  if [ -f "$run_dir/log.log" ] && grep -q "Round ${ROUNDS} completed" "$run_dir/log.log"; then
    log "$name already complete; skip"
    return 0
  fi
  if [ -e "$run_dir" ]; then
    stamp="$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$SAVE_ABS/_incomplete"
    mv "$run_dir" "$SAVE_ABS/_incomplete/${name}_${stamp}"
    log "moved incomplete $name -> _incomplete/${name}_${stamp}"
  fi

  # shellcheck disable=SC2086
  nohup "${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ENTRY" --cfg "$CFG" \
    --set "${COMMON[@]}" "exp.lr_decay_start=$start" $extra \
          "patch.init_seed=$seed" "exp.save_dir=$SAVE_ABS" "exp.name=$name" \
    >"$logf" 2>&1 &
  LAST_PID=$!
  echo "$LAST_PID" > "$LOG_DIR/${name}.pid"
  log "launched $name  seed=$seed  lr_decay_start=$start  GPU=$gpu  pid=$LAST_PID  log=$logf"
}

run_wave1() {
  # const s2024 (GPU A), deficit s2024 (GPU B), const s4 (GPU C)
  local pids=() rc=0 p
  run_job 0 "$GPU_A"; [ -n "$LAST_PID" ] && pids+=("$LAST_PID")
  run_job 2 "$GPU_B"; [ -n "$LAST_PID" ] && pids+=("$LAST_PID")
  run_job 1 "$GPU_C"; [ -n "$LAST_PID" ] && pids+=("$LAST_PID")
  if [ "${#pids[@]}" -gt 0 ]; then
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
  fi
  if [ "$rc" -eq 0 ]; then log "wave 1 complete (${#pids[@]} active jobs at launch)"; else echo "!! a run in wave 1 failed"; fi
  return "$rc"
}

run_wave2() {
  run_job 3 "$GPU_A" || return 1
  if [ -n "$LAST_PID" ]; then
    wait "$LAST_PID" || { echo "!! deficit_s4 failed"; return 1; }
  fi
  log "wave 2 complete"
}

run_wave4() {
  local pids=() rc=0 p
  run_job 0 "$GPU_A"; [ -n "$LAST_PID" ] && pids+=("$LAST_PID")
  run_job 1 "$GPU_B"; [ -n "$LAST_PID" ] && pids+=("$LAST_PID")
  run_job 2 "$GPU_C"; [ -n "$LAST_PID" ] && pids+=("$LAST_PID")
  run_job 3 "$GPU_D"; [ -n "$LAST_PID" ] && pids+=("$LAST_PID")
  if [ "${#pids[@]}" -gt 0 ]; then
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
  fi
  if [ "$rc" -eq 0 ]; then log "4-GPU wave complete (${#pids[@]} active jobs at launch)"; else echo "!! a run in the 4-GPU wave failed"; fi
  return "$rc"
}

# ---------------------------------------------------------------- main
check_setup
check_gpus

preflight_all || die "a preflight failed; inspect logs before continuing"
schedule_smoke || die "delayed-LR smoke test failed; do not launch D3b"

if [ "$MODE" = "all" ]; then
  if [ -n "$GPU_D" ]; then
    run_wave4 || die "a run in the 4-GPU wave failed; inspect logs and re-run the same command to resume"
  else
    run_wave1 || die "wave 1 had a failed run; inspect logs and re-run the same command to resume"
    run_wave2 || die "wave 2 had a failed run; inspect logs and re-run the same command to resume"
  fi
fi

cat <<MSG

D3b strict ${MODE} finished (completed runs are skipped when re-run).

Verify the schedule prefix against D3a and compare selected checkpoints:
  "$PY" experiments/probes/scale_multiplex/d3_trajectory_objective/d3b_analyze.py \\
      --d3a-dir results/temporal/scale_multiplex/D3a_strict \\
      --d3b-dir results/temporal/scale_multiplex/D3b_strict

Gate:
  * before the decay start, each D3b effect.csv must be identical to its same-seed D3a baseline;
  * after that, compare selected far/mid, far range 200-300 and mid coverage.
MSG
