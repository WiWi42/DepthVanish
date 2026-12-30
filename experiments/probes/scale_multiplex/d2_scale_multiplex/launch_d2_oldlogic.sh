#!/usr/bin/env bash
# =============================================================================
# D2 old-logic refinement probe: frozen r250 B0 + G1 mid-only refinement
#
# Two arms, one core variable (far-response hinge on/off):
#   P  oldlogic_P_parent  exact G0 parent anchor, mid-only equalized MSE, no far term
#   H  oldlogic_H_hinge   same + one-sided far hinge on 12 training far frames (delta .005)
#
# Common protocol:
#   anchor  D3a strict const/seed2024 r250 (B0, SHA below)
#   fine    G1 16x18 zero-mean detail (216 DOF); no G2
#   data    mid train frames only: 286-290, 295-300 (11 frames)
#   hinge   far train frames: 270-276, 281-285 (12 frames), B0-paired RNG
#   recipe  Adam lr 0.01 const, 60 rounds, ckpt every 10, strict deterministic,
#           equalize_frames=true, period_k=1, area_samples=4, init_noise=0
#           (exp.d2_oldlogic=1 for both arms; exp.d2_far_hinge=0/1 is the only variable)
#   report  five-seed CRN (0-4), Stage 1 evaluator; selection uses training frames only
#
# Usage (run from the repository root; server paths are the defaults):
#   bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_oldlogic.sh --preflight
#   bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_oldlogic.sh --smoke 0 1
#   bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_oldlogic.sh 0 1
#   bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_oldlogic.sh --report
#
# Environment overrides:
#   REPO, PY, ANCHOR, ANCHOR_SHA, OUT_ROOT, ROUNDS, LR, N_CHECKPOINT, FORCE=0|1
#   REPORT_GPU, REPORT_ROUNDS, MIN_FREE_MIB, DATA
#   SKIP_PREFLIGHT=1 (skip automatic CPU preflight in full mode)
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
ANCHOR="${ANCHOR:-$REPO/results/temporal/scale_multiplex/D3a_strict/d3as_const_s2024/round250/_unit.npy}"
ANCHOR_SHA="${ANCHOR_SHA:-47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2}"
OUT_ROOT="${OUT_ROOT:-$REPO/results/temporal/scale_multiplex/D2/oldlogic}"
ROUNDS="${ROUNDS:-60}"
LR="${LR:-0.01}"
N_CHECKPOINT="${N_CHECKPOINT:-10}"
FORCE="${FORCE:-0}"
REPORT_GPU="${REPORT_GPU:-}"
REPORT_ROUNDS="${REPORT_ROUNDS:-}"
MIN_FREE_MIB="${MIN_FREE_MIB:-20000}"
DATA="${DATA:-/data3/luqi/yxing/dataset/Virtual_KITTI2}"
SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"

CFG="$REPO/src/config/temporal/deeppruner.py"
ENTRY="$REPO/src/opt_video_case_d2.py"
LAUNCH_DIR="$REPO/experiments/probes/scale_multiplex/d2_scale_multiplex"
REPORT_PY="$LAUNCH_DIR/d2_oldlogic_report.py"
PREFLIGHT_PY="$LAUNCH_DIR/d2_preflight.py"
GRID_TEST="$LAUNCH_DIR/d2_grid_selftest.py"
LOGIC_TEST="$LAUNCH_DIR/d2_oldlogic_selftest.py"
CKPT="$REPO/src/model/_checkpoints/DeepPruner-best-kitti.tar"
MASK="$REPO/assets/masks/scene18_frame296_som_id5_mask.jpg.png"

log() { printf '==> %s\n' "$*"; }
die() { printf '!! %s\n' "$*" >&2; exit 1; }
usage() { sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; }

KILL_PIDS=()
cleanup() {
  local p
  for p in "${KILL_PIDS[@]:-}"; do
    [ -n "$p" ] && kill "$p" 2>/dev/null || true
  done
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

MODE="run"
GPUS=()
for arg in "$@"; do
  case "$arg" in
    --preflight) MODE="preflight" ;;
    --smoke) MODE="smoke" ;;
    --report) MODE="report" ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option: $arg (try --help)" ;;
    *) GPUS+=("$arg") ;;
  esac
done

cd "$REPO"
[ -f "$CFG" ] || die "missing config: $CFG"
[ -f "$ENTRY" ] || die "missing D2 entry: $ENTRY"
[ -f "$ANCHOR" ] || die "anchor missing: $ANCHOR (sync/fetch D3a raw round250 _unit.npy first)"
[ -f "$CKPT" ] || die "missing checkpoint: $CKPT"
[ -f "$MASK" ] || die "missing mask: $MASK"
[ -d "$DATA" ] || die "missing dataset: $DATA"
[ -x "$PY" ] || die "python not executable: $PY"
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
  local gpu="$1"
  local fr
  fr="$(free_mib "$gpu" || true)"
  case "$fr" in ''|*[!0-9]*) die "cannot read memory.free for GPU $gpu" ;; esac
  log "GPU $gpu memory.free=${fr} MiB"
  [ "$fr" -ge "$MIN_FREE_MIB" ] || die "GPU $gpu free=${fr} MiB < ${MIN_FREE_MIB} MiB; free it or pick another GPU"
}

# ---------------------------------------------------------------- CPU preflight
run_preflight() {
  local pdir="$OUT_ROOT/preflight"
  mkdir -p "$pdir"
  log "CPU preflight: grid + old-logic logic + anchor/board readback"
  PYTHONPATH="$REPO/src" "$PY" "$GRID_TEST" 2>&1 | tee "$pdir/d2_grid_selftest.log"
  PYTHONPATH="$REPO/src" "$PY" "$LOGIC_TEST" 2>&1 | tee "$pdir/d2_oldlogic_selftest.log"
  PYTHONPATH="$REPO/src" "$PY" "$PREFLIGHT_PY" \
    --stage g1 --anchor "$ANCHOR" --sha256 "$ANCHOR_SHA" --out "$pdir" \
    2>&1 | tee "$pdir/d2_preflight.log"
  log "preflight complete: $pdir"
}

# ---------------------------------------------------------------- one training arm
run_arm() {
  local arm="$1" hinge="$2" gpu="$3" root="$4" rounds="$5" ckpt="$6" name="$7"
  local run_dir="$root/$name"
  local logf="$root/logs/${name}.log"
  local pidfile="$root/logs/${name}.pid"
  local last_round
  last_round="$(printf '%03d' "$rounds")"
  mkdir -p "$root/logs"
  if [ -f "$run_dir/round${last_round}/_unit.npy" ] && [ "$FORCE" != "1" ]; then
    log "$name already has round${last_round}/_unit.npy; skipping (FORCE=1 to rerun)"
    echo 0 >"$pidfile"
    return 0
  fi
  if [ -d "$run_dir" ] && [ "$FORCE" != "1" ]; then
    die "partial run dir exists: $run_dir (set FORCE=1 to overwrite)"
  fi
  if [ "$FORCE" = "1" ]; then
    log "FORCE=1: removing $run_dir"
    rm -rf "$run_dir"
  fi
  check_gpu_free "$gpu"
  log "launch $name (arm=$arm hinge=$hinge rounds=$rounds GPU=$gpu)"
  local common=(
    "exp.gpu=0"
    "exp.save_dir=$root"
    "exp.name=$name"
    "exp.round=$rounds"
    "exp.n_checkpoint=$ckpt"
    "exp.log_grad_norm=false"
    "exp.deterministic=true"
    "exp.strict_deterministic=true"
    "exp.equalize_frames=true"
    "exp.min_cell_board_px=0.0"
    "exp.far_rounds=0"
    "exp.lr_schedule=const"
    "optimizer.lr=$LR"
    "exp.d2_stage=g1"
    "exp.d2_anchor=$ANCHOR"
    "exp.d2_anchor_sha256=$ANCHOR_SHA"
    "exp.d2_oldlogic=1"
    "exp.d2_far_hinge=$hinge"
    "exp.d2_far_hinge_delta=0.005"
    "patch.size=128,181"
    "patch.unit_size=32,45"
    "patch.init_noise=0.0"
    "model.loss.period_k=1"
    "deploy.train_frames=286,300"
    "deploy.holdout_frames=277,280,291,294"
    "deploy.set_cuts=285,300"
    "deploy.area_samples=4"
    "deploy.frame_mask_left=$MASK"
    "dataset.root=$DATA"
    "model.ckpt=$CKPT"
  )
  "${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ENTRY" --cfg "$CFG" \
    --set "${common[@]}" >"$logf" 2>&1 &
  echo "$!" >"$pidfile"
}

verify_arm() {
  local hinge="$1" root="$2" rounds="$3" name="$4"
  local run_dir="$root/$name"
  local logf="$root/logs/${name}.log"
  local last_round
  last_round="$(printf '%03d' "$rounds")"
  [ -f "$run_dir/round${last_round}/_unit.npy" ] || die "missing $run_dir/round${last_round}/_unit.npy"
  [ -f "$run_dir/round${last_round}/_b1.npy" ] || die "missing $run_dir/round${last_round}/_b1.npy"
  [ -f "$run_dir/round${last_round}/_readback.txt" ] || die "missing $run_dir/round${last_round}/_readback.txt"
  grep -q "Round ${last_round} completed" "$logf" || die "$name did not complete round $rounds"
  if grep -q "Traceback" "$logf"; then die "$name log has Traceback"; fi
  grep -q "D2 OLD-LOGIC PROTOCOL" "$logf" \
    || die "$name is missing the D2 old-logic protocol log"
  grep -q "give gradient 286-290,295-300 (11 frames)" "$logf" \
    || die "$name did not run the mid-only 11-frame data protocol"
  if [ "$hinge" = "1" ]; then
    grep -q "D2 FAR HINGE ENABLED" "$logf" || die "$name missing FAR HINGE enabled log"
    grep -q "D2 FAR HINGE B0 reference" "$logf" || die "$name missing FAR HINGE B0 reference log"
    [ -f "$run_dir/far_hinge.csv" ] || die "$name missing far_hinge.csv"
    [ -f "$run_dir/far_hinge_b0.csv" ] || die "$name missing far_hinge_b0.csv"
    local n_hinge_rows
    n_hinge_rows="$(awk 'NR>1{n++} END{print n+0}' "$run_dir/far_hinge.csv")"
    [ "$n_hinge_rows" -ge $((rounds * 12)) ] || die "$name far_hinge.csv has $n_hinge_rows rows, expected >= $((rounds * 12))"
  else
    grep -q "D2 FAR HINGE: OFF" "$logf" || die "$name missing FAR HINGE OFF log"
    [ ! -e "$run_dir/far_hinge.csv" ] || die "$name unexpectedly has far_hinge.csv"
  fi
  log "$name verified: round $rounds artifacts + log OK"
}

wait_arm() {
  local root="$1" name="$2" rounds="$3" hinge="$4"
  local pidfile="$root/logs/${name}.pid"
  local pid=""
  [ -f "$pidfile" ] && pid="$(cat "$pidfile")"
  if [ -n "$pid" ] && [ "$pid" != "0" ]; then
    wait "$pid" || { tail -100 "$root/logs/${name}.log" >&2; die "$name failed"; }
  fi
  verify_arm "$hinge" "$root" "$rounds" "$name"
}

register_arm_pid() {
  local root="$1" name="$2" p=""
  p="$(cat "$root/logs/${name}.pid" 2>/dev/null || true)"
  if [ -n "$p" ] && [ "$p" != "0" ]; then
    KILL_PIDS+=("$p")
  fi
}

# ---------------------------------------------------------------- smoke
run_smoke() {
  local root="$OUT_ROOT/smoke"
  local rounds=2 ckpt=1
  local gpu0="${GPUS[0]:-0}" gpu1="${GPUS[1]:-}"
  mkdir -p "$root/logs"
  run_preflight
  if [ -n "$gpu1" ] && [ "$gpu0" != "$gpu1" ]; then
    run_arm P 0 "$gpu0" "$root" "$rounds" "$ckpt" oldlogic_P_parent
    register_arm_pid "$root" oldlogic_P_parent
    run_arm H 1 "$gpu1" "$root" "$rounds" "$ckpt" oldlogic_H_hinge
    register_arm_pid "$root" oldlogic_H_hinge
    wait_arm "$root" oldlogic_P_parent "$rounds" 0
    wait_arm "$root" oldlogic_H_hinge "$rounds" 1
  else
    run_arm P 0 "$gpu0" "$root" "$rounds" "$ckpt" oldlogic_P_parent
    register_arm_pid "$root" oldlogic_P_parent
    wait_arm "$root" oldlogic_P_parent "$rounds" 0
    run_arm H 1 "$gpu0" "$root" "$rounds" "$ckpt" oldlogic_H_hinge
    register_arm_pid "$root" oldlogic_H_hinge
    wait_arm "$root" oldlogic_H_hinge "$rounds" 1
  fi
  log "smoke training complete; running report on r1..r2"
  run_report "$root" "1 2" "$gpu0"
  log "SMOKE PASS. Next: full run: bash $0 ${gpu0} ${gpu1:-0}"
}

# ---------------------------------------------------------------- report
run_report() {
  local root="${1:-$OUT_ROOT}"
  local report_rounds="${2:-$REPORT_ROUNDS}"
  local gpu="${3:-${REPORT_GPU:-0}}"
  local rdir="$root/report"
  local pdir="$root/oldlogic_P_parent"
  local hdir="$root/oldlogic_H_hinge"
  [ -d "$pdir" ] || die "missing parent-only run: $pdir"
  [ -d "$hdir" ] || die "missing far-hinge run: $hdir"
  if [ -z "$report_rounds" ]; then
    local d n
    report_rounds=""
    for d in "$pdir"/round[0-9][0-9][0-9]; do
      [ -d "$d" ] || continue
      n="${d##*round}"
      if [ -f "$hdir/round$(printf '%03d' "$((10#$n))")/_unit.npy" ]; then
        report_rounds="$report_rounds $(printf '%d' "$((10#$n))")"
      fi
    done
    report_rounds="${report_rounds# }"
    [ -n "$report_rounds" ] || die "no common checkpoints in $pdir and $hdir; set REPORT_ROUNDS"
  fi
  mkdir -p "$rdir"
  log "five-seed CRN report: $pdir + $hdir -> $rdir (rounds: $report_rounds, GPU $gpu)"
  # shellcheck disable=SC2086
  "${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$REPORT_PY" \
    --cfg "$CFG" \
    --set "dataset.root=$DATA" "model.ckpt=$CKPT" "deploy.frame_mask_left=$MASK" \
    --anchor "$ANCHOR" --anchor-sha256 "$ANCHOR_SHA" \
    --parent-only "$pdir" --far-hinge "$hdir" \
    --rounds $report_rounds --outdir "$rdir" \
    2>&1 | tee "$root/logs/report.log"
}

# ---------------------------------------------------------------- dispatch
case "$MODE" in
  preflight)
    run_preflight
    ;;
  report)
    if [ "${#GPUS[@]}" -ge 1 ]; then REPORT_GPU="${GPUS[0]}"; fi
    run_report
    ;;
  smoke)
    run_smoke
    ;;
  run)
    if [ "$SKIP_PREFLIGHT" != "1" ]; then run_preflight; fi
    gpu0="${GPUS[0]:-0}"
    gpu1="${GPUS[1]:-}"
    if [ -n "$gpu1" ] && [ "$gpu1" != "$gpu0" ]; then
      run_arm P 0 "$gpu0" "$OUT_ROOT" "$ROUNDS" "$N_CHECKPOINT" oldlogic_P_parent
      register_arm_pid "$OUT_ROOT" oldlogic_P_parent
      run_arm H 1 "$gpu1" "$OUT_ROOT" "$ROUNDS" "$N_CHECKPOINT" oldlogic_H_hinge
      register_arm_pid "$OUT_ROOT" oldlogic_H_hinge
      wait_arm "$OUT_ROOT" oldlogic_P_parent "$ROUNDS" 0
      wait_arm "$OUT_ROOT" oldlogic_H_hinge "$ROUNDS" 1
    else
      run_arm P 0 "$gpu0" "$OUT_ROOT" "$ROUNDS" "$N_CHECKPOINT" oldlogic_P_parent
      register_arm_pid "$OUT_ROOT" oldlogic_P_parent
      wait_arm "$OUT_ROOT" oldlogic_P_parent "$ROUNDS" 0
      run_arm H 1 "$gpu0" "$OUT_ROOT" "$ROUNDS" "$N_CHECKPOINT" oldlogic_H_hinge
      register_arm_pid "$OUT_ROOT" oldlogic_H_hinge
      wait_arm "$OUT_ROOT" oldlogic_H_hinge "$ROUNDS" 1
    fi
    log "full training complete. Next: bash $0 --report"
    ;;
esac
