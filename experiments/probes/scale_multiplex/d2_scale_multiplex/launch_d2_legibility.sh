#!/usr/bin/env bash
# =============================================================================
# D2 Route 1b high-legibility packet + naive sensitivity scan
#
# Protocol: docs/scale_multiplex/d2/legibility_stage0_route1_protocol.md (v1)
# Settings: docs/scale_multiplex/d2/legibility_route1b_settings.md
#
# What it does
#   - preflight: grid + old-logic + legibility self-tests, g0g1/g1 board preflight
#   - default  : train R1b (main), R1a (G1-only control), C0 (no-clarity control),
#                then prepare -> GPU eval shards -> CPU report (default packet)
#   - scan     : after the default report exists, train S1-S5 and S7-S10 (S6 skipped),
#                then report scan arms + R1b reference (includes controls)
#   - training uses a dynamic GPU queue: up to one job per distinct GPU, and a queued
#     arm starts as soon as any GPU is released. Report eval shards default to one per GPU.
#   - report/reclassify modes run the report without retraining; reclassify is CPU-only
#     and applies a new visual_review.json without repeating GPU evaluation.
#
# Usage (run from the repository root; server paths are defaults):
#   bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --preflight
#   GPUS="0 1 2 3 4 5" bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --smoke
#   GPUS="0 1 2 3 4 5" bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --default
#   GPUS="0 1 2 3 4 5" bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --scan
#   GPUS="0 1 2 3 4 5" bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --all
#   bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --reclassify-default
#   bash experiments/probes/scale_multiplex/d2_scale_multiplex/launch_d2_legibility.sh --reclassify-scan
#
# GPUs: pass your actual IDs positionally or via GPUS (example: six idle GPUs 0..5).
# Visual review: after a report writes contact_sheets/ and visual_review_template.json,
# copy it to <report>/visual_review.json, edit true/false/null, then run the matching
# --reclassify-* mode (or set VISUAL_REVIEW=/path/to/file.json).
#
# Environment overrides:
#   REPO, PY, DATA, GPUS, ANCHOR, ANCHOR_SHA, OUT_ROOT, RUN_ROOT, REPORT_DEFAULT,
#   REPORT_SCAN, H_RUN, P_RUN, H_R040, H_R060, P_R060, MIN_FREE_MIB, FORCE=0|1,
#   SKIP_PREFLIGHT=1, KEEP_SHARDS=1, VISUAL_REVIEW, VISUAL_PASS, VISUAL_REJECT,
#   REPORT_SHARDS (default = number of GPUs, capped at 8), POLL_SECONDS (queue poll, default 3)
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
DATA="${DATA:-/data3/luqi/yxing/dataset/Virtual_KITTI2}"
ANCHOR="${ANCHOR:-$REPO/results/temporal/scale_multiplex/D3a_strict/d3as_const_s2024/round250/_unit.npy}"
ANCHOR_SHA="${ANCHOR_SHA-47ef9cb3756d24073760fc2e11777b769e7003b3bc352fc364cac0c694825cc2}"
H_RUN="${H_RUN:-$REPO/results/temporal/scale_multiplex/D2/oldlogic/oldlogic_H_hinge}"
P_RUN="${P_RUN:-$REPO/results/temporal/scale_multiplex/D2/oldlogic/oldlogic_P_parent}"
H_R040="${H_R040:-40}"
H_R060="${H_R060:-60}"
P_R060="${P_R060:-60}"
OUT_ROOT="${OUT_ROOT:-$REPO/results/temporal/scale_multiplex/D2/legibility_route1b}"
RUN_ROOT="${RUN_ROOT:-$OUT_ROOT/runs}"
REPORT_DEFAULT="${REPORT_DEFAULT:-$OUT_ROOT/report_default}"
REPORT_SCAN="${REPORT_SCAN:-$OUT_ROOT/report_scan}"
MIN_FREE_MIB="${MIN_FREE_MIB:-20000}"
FORCE="${FORCE:-0}"
SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"
KEEP_SHARDS="${KEEP_SHARDS:-0}"
VISUAL_REVIEW="${VISUAL_REVIEW:-}"
VISUAL_PASS="${VISUAL_PASS:-}"
VISUAL_REJECT="${VISUAL_REJECT:-}"
REPORT_SHARDS="${REPORT_SHARDS:-}"
GPUS_ENV="${GPUS:-}"

CFG="$REPO/src/config/temporal/deeppruner.py"
ENTRY="$REPO/src/opt_video_case_d2.py"
LAUNCH_DIR="$REPO/experiments/probes/scale_multiplex/d2_scale_multiplex"
REPORT_PY="$LAUNCH_DIR/d2_legibility_report.py"
PREFLIGHT_PY="$LAUNCH_DIR/d2_preflight.py"
GRID_TEST="$LAUNCH_DIR/d2_grid_selftest.py"
OLDLOGIC_TEST="$LAUNCH_DIR/d2_oldlogic_selftest.py"
LEGIBILITY_TEST="$LAUNCH_DIR/d2_legibility_selftest.py"
CKPT="$REPO/src/model/_checkpoints/DeepPruner-best-kitti.tar"
MASK="$REPO/assets/masks/scene18_frame296_som_id5_mask.jpg.png"

log() { printf '==> %s\n' "$*"; }
die() { printf '!! %s\n' "$*" >&2; exit 1; }
usage() { sed -n '2,37p' "$0" | sed 's/^# \{0,1\}//'; }

KILL_PIDS=()
cleanup() {
  local p
  for p in "${KILL_PIDS[@]:-}"; do
    [ -n "$p" ] && kill "$p" 2>/dev/null || true
  done
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

MODE=""
GPUS=()
for arg in "$@"; do
  case "$arg" in
    --preflight) MODE="preflight" ;;
    --smoke) MODE="smoke" ;;
    --default) MODE="default" ;;
    --scan) MODE="scan" ;;
    --all) MODE="all" ;;
    --train-default) MODE="train_default" ;;
    --train-scan) MODE="train_scan" ;;
    --report-default) MODE="report_default" ;;
    --report-scan) MODE="report_scan" ;;
    --reclassify-default) MODE="reclassify_default" ;;
    --reclassify-scan) MODE="reclassify_scan" ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option: $arg (try --help)" ;;
    *) GPUS+=("$arg") ;;
  esac
done
[ -n "$MODE" ] || { usage; exit 2; }

# GPUs may come from positional args or the GPUS environment variable.
if [ "${#GPUS[@]}" -eq 0 ] && [ -n "$GPUS_ENV" ]; then
  # shellcheck disable=SC2206
  GPUS=($GPUS_ENV)
fi
if [ "${#GPUS[@]}" -gt 0 ]; then
  # Accept both space-separated (GPUS="0 1 2 3 4 5") and comma-separated forms.
  _gpu_flat="$(printf '%s ' "${GPUS[@]}" | tr ',' ' ')"
  # shellcheck disable=SC2206
  GPUS=($_gpu_flat)
fi
if [ "${#GPUS[@]}" -gt 0 ]; then
  _gpu_uniq="$(printf '%s\n' "${GPUS[@]}" | sort -u | wc -l | tr -d ' ')"
  [ "$_gpu_uniq" -eq "${#GPUS[@]}" ] || \
    die "duplicate GPU IDs in GPUS=(${GPUS[*]}); concurrent jobs need distinct devices"
fi

cd "$REPO"
[ -f "$CFG" ] || die "missing config: $CFG"
[ -f "$ENTRY" ] || die "missing D2 entry: $ENTRY"
[ -f "$ANCHOR" ] || die "anchor missing: $ANCHOR"
[ -f "$CKPT" ] || die "missing checkpoint: $CKPT"
[ -f "$MASK" ] || die "missing mask: $MASK"
[ -d "$DATA" ] || die "missing dataset: $DATA"
[ -x "$PY" ] || die "python not executable: $PY"
mkdir -p "$OUT_ROOT" "$RUN_ROOT/logs" "$REPORT_DEFAULT/logs" "$REPORT_SCAN/logs"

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
  [ "$fr" -ge "$MIN_FREE_MIB" ] || die "GPU $gpu free=${fr} MiB < ${MIN_FREE_MIB} MiB; free it or pick another GPU"
}

require_gpus() {
  [ "${#GPUS[@]}" -ge 1 ] || die "training/report evaluation needs at least one GPU; pass IDs positionally or set GPUS='6 7'"
}

# Read the frozen profile for an arm from src/utils/d2_legibility.py (single source of truth).
arm_config_lines() {
  local arm="$1"
  PYTHONPATH="$REPO/src" "$PY" -c 'import sys; from utils import d2_legibility as L; c=L.expected_config(sys.argv[1]); print("\n".join(f"{k}={v}" for k, v in c.items()))' "$arm"
}

arm_final_round() {
  local arm="$1"
  arm_config_lines "$arm" | awk -F= '$1=="exp.round"{print $2}'
}

# ---------------------------------------------------------------- preflight
run_preflight() {
  local pdir="$OUT_ROOT/preflight"
  mkdir -p "$pdir"
  log "CPU preflight: grid + old-logic + legibility self-tests + g0g1/g1 board preflight"
  PYTHONPATH="$REPO/src" "$PY" "$GRID_TEST" 2>&1 | tee "$pdir/d2_grid_selftest.log"
  PYTHONPATH="$REPO/src" "$PY" "$OLDLOGIC_TEST" 2>&1 | tee "$pdir/d2_oldlogic_selftest.log"
  PYTHONPATH="$REPO/src" "$PY" "$LEGIBILITY_TEST" 2>&1 | tee "$pdir/d2_legibility_selftest.log"
  PYTHONPATH="$REPO/src" "$PY" "$PREFLIGHT_PY" \
    --stage g0g1 --anchor "$ANCHOR" --sha256 "$ANCHOR_SHA" --out "$pdir/g0g1" \
    2>&1 | tee "$pdir/d2_preflight_g0g1.log"
  PYTHONPATH="$REPO/src" "$PY" "$PREFLIGHT_PY" \
    --stage g1 --anchor "$ANCHOR" --sha256 "$ANCHOR_SHA" --out "$pdir/g1" \
    2>&1 | tee "$pdir/d2_preflight_g1.log"
  log "preflight complete: $pdir"
}

# ---------------------------------------------------------------- training
launch_arm() {
  local arm="$1" gpu="$2"
  local run_dir="$RUN_ROOT/$arm"
  local logf="$RUN_ROOT/logs/${arm}.log"
  local pidfile="$RUN_ROOT/logs/${arm}.pid"
  local donefile="$RUN_ROOT/logs/${arm}.done"
  local final
  final="$(arm_final_round "$arm")"
  [ -n "$final" ] || die "cannot determine final round for $arm"
  local last_round
  last_round="$(printf '%03d' "$final")"
  mkdir -p "$RUN_ROOT/logs"
  if [ -f "$run_dir/round${last_round}/_unit.npy" ] && [ -f "$run_dir/clarity_calibration.json" ] \
     && [ "$FORCE" != "1" ]; then
    log "$arm already has round${last_round} + calibration; skipping (FORCE=1 to rerun)"
    rm -f "$donefile"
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
  log "launch $arm (GPU=$gpu, final round=$final)"

  local -a arm_cfg=()
  local kv
  while IFS= read -r kv; do
    [ -n "$kv" ] && arm_cfg+=("$kv")
  done < <(arm_config_lines "$arm")

  local common=(
    "exp.gpu=0"
    "exp.save_dir=$RUN_ROOT"
    "exp.name=$arm"
    "exp.log_grad_norm=false"
    "exp.deterministic=true"
    "exp.strict_deterministic=true"
    "exp.equalize_frames=true"
    "exp.min_cell_board_px=0.0"
    "exp.far_rounds=0"
    "exp.lr_schedule=const"
    "exp.d2_oldlogic=0"
    "exp.d2_legibility=1"
    "exp.d2_anchor=$ANCHOR"
    "exp.d2_anchor_sha256=$ANCHOR_SHA"
    "exp.d2_far_hinge=1"
    "exp.d2_far_hinge_delta=0.005"
    "exp.d2_clarity_probe_std=0.01"
    "exp.d2_clarity_probe_seed=0"
    "model.loss.alpha=0"
    "model.loss.gamma=0"
    "model.loss.binarize_ste=false"
    "model.loss.period_k=1"
    "patch.size=128,181"
    "patch.unit_size=32,45"
    "patch.init_noise=0.0"
    "deploy.train_frames=286,300"
    "deploy.holdout_frames=277,280,291,294"
    "deploy.set_cuts=285,300"
    "deploy.area_samples=4"
    "deploy.eot_psf_range=0,0"
    "deploy.eot_shift_px=0.0"
    "deploy.frame_mask_left=$MASK"
    "dataset.root=$DATA"
    "model.ckpt=$CKPT"
  )
  # Run the trainer inside a small wrapper that writes an explicit done marker.  The
  # dynamic scheduler polls these markers (portable to Bash 3.2+, no `wait -n -p`
  # dependency), while the wrapper's trap forwards INT/TERM to the Python child.
  rm -f "$donefile"
  (
    set +e
    _d2_child=0
    trap 'kill "$_d2_child" 2>/dev/null || true' INT TERM
    "${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ENTRY" --cfg "$CFG" \
      --set "${common[@]}" "${arm_cfg[@]}" >"$logf" 2>&1 &
    _d2_child=$!
    wait "$_d2_child"
    _d2_rc=$?
    printf '%s\n' "$_d2_rc" >"$donefile"
    exit "$_d2_rc"
  ) &
  echo "$!" >"$pidfile"
}

verify_arm() {
  local arm="$1"
  local run_dir="$RUN_ROOT/$arm"
  local logf="$RUN_ROOT/logs/${arm}.log"
  local final last_round
  final="$(arm_final_round "$arm")"
  last_round="$(printf '%03d' "$final")"
  [ -f "$run_dir/round${last_round}/_unit.npy" ] || die "$arm: missing round${last_round}/_unit.npy"
  [ -f "$run_dir/round${last_round}/_g0.npy" ] || die "$arm: missing round${last_round}/_g0.npy"
  [ -f "$run_dir/round${last_round}/_b1.npy" ] || die "$arm: missing round${last_round}/_b1.npy"
  [ -f "$run_dir/round${last_round}/_detail.npy" ] || die "$arm: missing round${last_round}/_detail.npy"
  [ -f "$run_dir/round${last_round}/_readback.txt" ] || die "$arm: missing round${last_round}/_readback.txt"
  [ -f "$run_dir/clarity_calibration.json" ] || die "$arm: missing clarity_calibration.json"
  [ -f "$run_dir/clarity.csv" ] || die "$arm: missing clarity.csv"
  [ -f "$run_dir/legibility_protocol.json" ] || die "$arm: missing legibility_protocol.json"
  grep -q "Round ${last_round} completed" "$logf" || die "$arm did not complete round $final"
  if grep -q "Traceback" "$logf"; then die "$arm log has Traceback"; fi
  grep -q "D2 LEGIBILITY PROTOCOL" "$logf" || die "$arm missing D2 LEGIBILITY PROTOCOL log"
  grep -q "D2 FAR HINGE ENABLED" "$logf" || die "$arm missing FAR HINGE enabled log"
  grep -q "CLARITY CALIBRATED at B0" "$logf" || die "$arm missing clarity calibration log"
  local n_rows n_hinge
  n_rows="$(awk 'NR>1{n++} END{print n+0}' "$run_dir/clarity.csv")"
  [ "$n_rows" -ge "$final" ] || die "$arm clarity.csv has $n_rows rows, expected >= $final"
  n_hinge="$(awk 'NR>1{n++} END{print n+0}' "$run_dir/far_hinge.csv")"
  [ "$n_hinge" -ge $((final * 12)) ] || die "$arm far_hinge.csv has $n_hinge rows, expected >= $((final * 12))"
  PYTHONPATH="$REPO/src" "$PY" - "$run_dir" "$arm" <<'PY' || die "$arm calibration/readback sanity failed"
import json, sys
from pathlib import Path
run, arm = Path(sys.argv[1]), sys.argv[2]
cal = json.loads((run / "clarity_calibration.json").read_text())
assert cal["arm"] == arm and cal["calibration"]["mid_grad_norm_at_init"] > 0
proto = json.loads((run / "legibility_protocol.json").read_text())
assert proto["arm"] == arm and proto["smoke"] is False
rb = (run / f"round{int(max(int(p.name[5:]) for p in run.glob('round[0-9][0-9][0-9]'))):03d}" / "_readback.txt").read_text()
assert f"d2_arm={arm}" in rb and "d2_legibility=1" in rb and "d2_far_hinge=1" in rb
assert "d2_legibility_smoke=0" in rb and "d2_strict_deterministic=1" in rb
if arm == "R1a":
    assert "G0_minus_B0=0.00000000e+00" in rb
PY
  log "$arm verified: final round $final artifacts + log OK"
}

run_arms_scheduled() {
  # Keep one job per distinct GPU and refill each GPU as soon as its arm finishes.
  # This matters for the 9-arm scan on 6 GPUs: S7 (120 rounds) runs throughout while
  # the 60-round arms fill the other five GPUs and then the freed slots.
  local -a pending=("$@")
  local -a running=()
  local -a free_gpus=("${GPUS[@]}")
  local arm gpu pid pidfile donefile rc entry n="${#GPUS[@]}"
  [ "$n" -ge 1 ] || die "no GPUs configured"
  [ "${#pending[@]}" -gt 0 ] || return 0
  log "dynamic GPU queue: ${#pending[@]} arm(s), ${#free_gpus[@]} GPU(s), poll=${POLL_SECONDS:-3}s"

  while [ "${#pending[@]}" -gt 0 ] || [ "${#running[@]}" -gt 0 ]; do
    while [ "${#pending[@]}" -gt 0 ] && [ "${#free_gpus[@]}" -gt 0 ]; do
      arm="${pending[0]}"
      if [ "${#pending[@]}" -gt 1 ]; then pending=("${pending[@]:1}"); else pending=(); fi
      gpu="${free_gpus[0]}"
      if [ "${#free_gpus[@]}" -gt 1 ]; then free_gpus=("${free_gpus[@]:1}"); else free_gpus=(); fi
      launch_arm "$arm" "$gpu"
      pidfile="$RUN_ROOT/logs/${arm}.pid"
      pid="$(cat "$pidfile" 2>/dev/null || echo 0)"
      if [ -z "$pid" ] || [ "$pid" = "0" ]; then
        verify_arm "$arm"
        free_gpus+=("$gpu")
      else
        KILL_PIDS+=("$pid")
        running+=("${gpu}|${arm}|${pid}")
        log "  running $arm on GPU $gpu (pid $pid); pending=${#pending[@]}"
      fi
    done
    [ "${#running[@]}" -gt 0 ] || break
    sleep "${POLL_SECONDS:-3}"
    local -a still=()
    for entry in "${running[@]}"; do
      IFS='|' read -r gpu arm pid <<<"$entry"
      donefile="$RUN_ROOT/logs/${arm}.done"
      if [ -f "$donefile" ]; then
        wait "$pid" 2>/dev/null || true
        rc="$(cat "$donefile" 2>/dev/null || echo 1)"
        if [ "$rc" != "0" ]; then
          tail -120 "$RUN_ROOT/logs/${arm}.log" >&2 || true
          die "$arm failed (exit $rc)"
        fi
        verify_arm "$arm"
        free_gpus+=("$gpu")
        log "$arm finished; GPU $gpu freed"
      else
        if ! kill -0 "$pid" 2>/dev/null; then
          wait "$pid" 2>/dev/null || true
          if [ ! -f "$donefile" ]; then
            tail -120 "$RUN_ROOT/logs/${arm}.log" >&2 || true
            die "$arm ended without a done marker"
          fi
        fi
        still+=("$entry")
      fi
    done
    if [ "${#still[@]}" -gt 0 ]; then running=("${still[@]}"); else running=(); fi
  done
}

train_default() {
  require_gpus
  if [ "$SKIP_PREFLIGHT" != "1" ]; then run_preflight; fi
  log "Training default Route 1b packet on GPUs: ${GPUS[*]}"
  run_arms_scheduled R1b R1a C0
  log "Default training complete"
}

train_scan() {
  require_gpus
  [ -f "$REPORT_DEFAULT/report.txt" ] || die "default report missing ($REPORT_DEFAULT/report.txt); run --default first (protocol: scan after default report)"
  if [ "$SKIP_PREFLIGHT" != "1" ]; then run_preflight; fi
  log "Training naive scan S1-S5, S7-S10 (S6 skipped) on GPUs: ${GPUS[*]}"
  # S7 (120 rounds) is queued first so it runs throughout; each 60-round arm starts as
  # soon as a GPU is free.
  run_arms_scheduled S7 S1 S2 S3 S4 S5 S8 S9 S10
  log "Scan training complete (S6 skipped: no far-safe clear G0 initialization from Stage 0)"
}

# ---------------------------------------------------------------- smoke
run_smoke() {
  require_gpus
  if [ "$SKIP_PREFLIGHT" != "1" ]; then run_preflight; fi
  local root="$OUT_ROOT/smoke"
  local arm="R1b"
  local run_dir="$root/$arm"
  local logf="$root/logs/${arm}.log"
  mkdir -p "$root/logs"
  if [ -f "$run_dir/round002/_unit.npy" ] && [ "$FORCE" != "1" ]; then
    log "smoke run already present at $run_dir (FORCE=1 to rerun)"
    return 0
  fi
  if [ -d "$run_dir" ] && [ "$FORCE" != "1" ]; then
    die "partial smoke dir exists: $run_dir (set FORCE=1 to overwrite)"
  fi
  if [ "$FORCE" = "1" ]; then rm -rf "$run_dir"; fi
  local gpu="${GPUS[0]}"
  check_gpu_free "$gpu"
  log "launch R1b smoke (2 rounds, checkpoint 1, GPU=$gpu); NOT a scientific result"
  local -a arm_cfg=()
  local kv
  while IFS= read -r kv; do
    [ -n "$kv" ] && arm_cfg+=("$kv")
  done < <(arm_config_lines "$arm")
  local common=(
    "exp.gpu=0"
    "exp.save_dir=$root"
    "exp.name=$arm"
    "exp.log_grad_norm=false"
    "exp.deterministic=true"
    "exp.strict_deterministic=true"
    "exp.equalize_frames=true"
    "exp.min_cell_board_px=0.0"
    "exp.far_rounds=0"
    "exp.lr_schedule=const"
    "exp.d2_oldlogic=0"
    "exp.d2_legibility=1"
    "exp.d2_legibility_smoke=1"
    "exp.d2_anchor=$ANCHOR"
    "exp.d2_anchor_sha256=$ANCHOR_SHA"
    "exp.d2_far_hinge=1"
    "exp.d2_far_hinge_delta=0.005"
    "exp.d2_clarity_probe_std=0.01"
    "exp.d2_clarity_probe_seed=0"
    "model.loss.alpha=0"
    "model.loss.gamma=0"
    "model.loss.binarize_ste=false"
    "model.loss.period_k=1"
    "patch.size=128,181"
    "patch.unit_size=32,45"
    "patch.init_noise=0.0"
    "deploy.train_frames=286,300"
    "deploy.holdout_frames=277,280,291,294"
    "deploy.set_cuts=285,300"
    "deploy.area_samples=4"
    "deploy.eot_psf_range=0,0"
    "deploy.eot_shift_px=0.0"
    "deploy.frame_mask_left=$MASK"
    "dataset.root=$DATA"
    "model.ckpt=$CKPT"
  )
  "${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ENTRY" --cfg "$CFG" \
    --set "${common[@]}" "${arm_cfg[@]}" "exp.round=2" "exp.n_checkpoint=1" \
    >"$logf" 2>&1 &
  local pid="$!"
  KILL_PIDS+=("$pid")
  if ! wait "$pid"; then
    log "smoke failed; tail $logf:"
    tail -120 "$logf" >&2 || true
    die "Route 1b smoke failed"
  fi
  local last_round="002"
  [ -f "$run_dir/round${last_round}/_unit.npy" ] || die "smoke missing round${last_round}/_unit.npy"
  [ -f "$run_dir/round${last_round}/_g0.npy" ] || die "smoke missing round${last_round}/_g0.npy"
  [ -f "$run_dir/round${last_round}/_b1.npy" ] || die "smoke missing round${last_round}/_b1.npy"
  [ -f "$run_dir/round${last_round}/_detail.npy" ] || die "smoke missing round${last_round}/_detail.npy"
  [ -f "$run_dir/round${last_round}/_readback.txt" ] || die "smoke missing _readback.txt"
  [ -f "$run_dir/clarity.csv" ] || die "smoke missing clarity.csv"
  [ -f "$run_dir/clarity_calibration.json" ] || die "smoke missing clarity_calibration.json"
  [ -f "$run_dir/legibility_protocol.json" ] || die "smoke missing legibility_protocol.json"
  [ -f "$run_dir/far_hinge.csv" ] || die "smoke missing far_hinge.csv"
  grep -q "Round 002 completed" "$logf" || die "smoke did not complete round 2"
  if grep -q "Traceback" "$logf"; then die "smoke log has Traceback"; fi
  grep -q "D2 LEGIBILITY SMOKE" "$logf" || die "smoke missing LEGIBILITY SMOKE log"
  grep -q "CLARITY CALIBRATED at B0" "$logf" || die "smoke missing clarity calibration"
  [ "$(awk 'NR>1{n++} END{print n+0}' "$run_dir/clarity.csv")" -eq 2 ] || die "smoke clarity.csv should have 2 rows"
  [ "$(awk 'NR>1{n++} END{print n+0}' "$run_dir/far_hinge.csv")" -ge 24 ] || die "smoke far_hinge.csv has < 24 rows"
  grep -q "lambda_tv0=" "$run_dir/round001/_readback.txt" || die "smoke round001 readback missing lambdas"
  grep -q "lambda_tv0=" "$run_dir/round002/_readback.txt" || die "smoke round002 readback missing lambdas"
  PYTHONPATH="$REPO/src" "$PY" - "$run_dir" <<'PY' || die "smoke metadata check failed"
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
proto = json.loads((run / "legibility_protocol.json").read_text())
cal = json.loads((run / "clarity_calibration.json").read_text())
assert proto["smoke"] is True and proto["arm"] == "R1b"
assert cal["arm"] == "R1b" and cal["calibration"]["mid_grad_norm_at_init"] > 0
for r in ("001", "002"):
    rb = (run / f"round{r}" / "_readback.txt").read_text()
    assert "d2_legibility_smoke=1" in rb and "d2_strict_deterministic=1" in rb
PY
  log "SMOKE PASS: R1b 2-round plumbing verified (not reportable). Next: --default"
}

# ---------------------------------------------------------------- report
_visual_args() {
  local -a out=()
  if [ -n "$VISUAL_REVIEW" ]; then out+=("--visual-review" "$VISUAL_REVIEW"); fi
  if [ -n "$VISUAL_PASS" ]; then
    local IFS=','
    # shellcheck disable=SC2206
    local -a vp=($VISUAL_PASS)
    out+=("--visual-pass" "${vp[@]}")
  fi
  if [ -n "$VISUAL_REJECT" ]; then
    local IFS=','
    # shellcheck disable=SC2206
    local -a vr=($VISUAL_REJECT)
    out+=("--visual-reject" "${vr[@]}")
  fi
  if [ "${#out[@]}" -gt 0 ]; then
    printf '%s\n' "${out[@]}"
  fi
}

report_prepare() {
  local arms="$1" rdir="$2"
  mkdir -p "$rdir"
  log "report prepare ($arms): $rdir"
  PYTHONPATH="$REPO/src" "$PY" "$REPORT_PY" --mode prepare --arms "$arms" \
    --run-root "$RUN_ROOT" --outdir "$rdir" \
    --anchor "$ANCHOR" --anchor-sha256 "$ANCHOR_SHA" \
    --h-run "$H_RUN" --p-run "$P_RUN" \
    --h-r040 "$H_R040" --h-r060 "$H_R060" --p-r060 "$P_R060" \
    2>&1 | tee "$rdir/logs/prepare.log"
}

report_eval() {
  local arms="$1" rdir="$2"
  require_gpus
  local nshards
  if [ -n "$REPORT_SHARDS" ]; then
    nshards="$REPORT_SHARDS"
  else
    nshards="${#GPUS[@]}"
    [ "$nshards" -le 8 ] || nshards=8
  fi
  [ "$nshards" -ge 1 ] || die "invalid REPORT_SHARDS=$nshards"
  [ "$nshards" -le "${#GPUS[@]}" ] || \
    die "REPORT_SHARDS=$nshards exceeds the number of GPUs (${#GPUS[@]}); lower it or provide more GPUs"
  if [ "$KEEP_SHARDS" != "1" ]; then
    rm -f "$rdir"/shards/shard_*_per_frame.csv "$rdir"/shards/shard_*_meta.json
  fi
  mkdir -p "$rdir/shards" "$rdir/logs"
  log "report eval ($arms): $nshards shard(s) on GPUs ${GPUS[*]}"
  local i gpu logf pid
  local -a pids=()
  for ((i = 0; i < nshards; i++)); do
    gpu="${GPUS[$((i % ${#GPUS[@]}))]}"
    check_gpu_free "$gpu"
    logf="$rdir/logs/shard_${i}.log"
    CUDA_VISIBLE_DEVICES="$gpu" "${BASE_ENV[@]}" "$PY" "$REPORT_PY" --mode eval \
      --arms "$arms" --run-root "$RUN_ROOT" --outdir "$rdir" \
      --num-shards "$nshards" --shard-index "$i" \
      --anchor "$ANCHOR" --anchor-sha256 "$ANCHOR_SHA" \
      --cfg "$CFG" --set "dataset.root=$DATA" "model.ckpt=$CKPT" \
      "patch.size=128,181" "patch.unit_size=32,45" \
      "deploy.frame_mask_left=$MASK" \
      >"$logf" 2>&1 &
    pid="$!"
    pids+=("$pid"); KILL_PIDS+=("$pid")
    log "  shard $i -> GPU $gpu (pid $pid)"
  done
  for ((i = 0; i < nshards; i++)); do
    if ! wait "${pids[$i]}"; then
      log "shard $i failed; tail $rdir/logs/shard_${i}.log:"
      tail -120 "$rdir/logs/shard_${i}.log" >&2 || true
      die "Route 1b report eval shard $i failed"
    fi
  done
  log "report eval complete: $rdir/shards"
}

report_classify() {
  local arms="$1" rdir="$2"
  local -a vargs=()
  while IFS= read -r line; do
    [ -n "$line" ] && vargs+=("$line")
  done < <(_visual_args)
  local logf="$rdir/logs/report.log"
  mkdir -p "$rdir/logs"
  log "report classify ($arms): $rdir"
  PYTHONPATH="$REPO/src" "$PY" "$REPORT_PY" --mode report --arms "$arms" \
    --run-root "$RUN_ROOT" --outdir "$rdir" \
    --anchor "$ANCHOR" --anchor-sha256 "$ANCHOR_SHA" \
    --h-run "$H_RUN" --p-run "$P_RUN" \
    --h-r040 "$H_R040" --h-r060 "$H_R060" --p-r060 "$P_R060" \
    ${vargs[@]+"${vargs[@]}"} 2>&1 | tee "$logf"
}

report_packet() {
  local arms="$1" rdir="$2"
  report_prepare "$arms" "$rdir"
  report_eval "$arms" "$rdir"
  report_classify "$arms" "$rdir"
}

report_default() {
  require_gpus
  report_packet default "$REPORT_DEFAULT"
  log "Default report complete: $REPORT_DEFAULT/report.txt"
  log "Visual review: fill $REPORT_DEFAULT/visual_review.json then run --reclassify-default"
}

report_scan() {
  require_gpus
  [ -f "$REPORT_DEFAULT/report.txt" ] || die "default report missing; run --default or --report-default first"
  report_packet scan "$REPORT_SCAN"
  log "Scan report complete: $REPORT_SCAN/report.txt"
  log "Visual review: fill $REPORT_SCAN/visual_review.json then run --reclassify-scan"
}

reclassify_default() {
  report_classify default "$REPORT_DEFAULT"
  log "Reclassified default report (CPU only): $REPORT_DEFAULT/report.txt"
}

reclassify_scan() {
  report_classify scan "$REPORT_SCAN"
  log "Reclassified scan report (CPU only): $REPORT_SCAN/report.txt"
}

# ---------------------------------------------------------------- dispatch
case "$MODE" in
  preflight) run_preflight ;;
  smoke) run_smoke ;;
  default)
    train_default
    report_default
    ;;
  scan)
    [ -f "$REPORT_DEFAULT/report.txt" ] || die "default report missing; run --default first"
    train_scan
    report_scan
    ;;
  all)
    train_default
    report_default
    train_scan
    report_scan
    log "All Route 1b default + scan runs complete"
    ;;
  train_default) train_default ;;
  train_scan) train_scan ;;
  report_default) report_default ;;
  report_scan) report_scan ;;
  reclassify_default) reclassify_default ;;
  reclassify_scan) reclassify_scan ;;
  *) die "unhandled mode: $MODE" ;;
esac
