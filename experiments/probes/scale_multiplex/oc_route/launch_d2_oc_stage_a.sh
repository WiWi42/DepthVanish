#!/usr/bin/env bash
# =============================================================================
# Scale-multiplex Stage A — forward-only far-observation audit launcher
#
# Protocol: docs/scale_multiplex/redesign/stage_a/protocol.md
# Runner:   experiments/probes/scale_multiplex/oc_route/d2_oc_stage_a.py
#
# Modes:
#   MODE=anchor-audit  CPU only: clarity/contact sheets + D3a curve for B0/R140/R200/R210.
#   MODE=all           server: prepare -> eval b0 -> report -> eval anchors -> report.
#   MODE=prepare       server: build operator, rank/nullspace, project all candidates.
#   MODE=eval-b0       GPU: anchors/controls + B0 tolerance ladder.
#   MODE=eval-anchors  GPU: R140/R210 at the frozen setting (reads freeze.json).
#   MODE=report        CPU: merge, apply freeze/anchor rules, write Stage A report.
#
# Server usage (from repository root):
#   MODE=all GPU=0 bash experiments/probes/scale_multiplex/oc_route/launch_d2_oc_stage_a.sh
#   MODE=anchor-audit bash experiments/probes/scale_multiplex/oc_route/launch_d2_oc_stage_a.sh
#
# Environment overrides: REPO, PY, GPU, MIN_FREE_MIB, OUT_ROOT, CFG, DATA, CHECKPOINT, MASK,
#                        FORCE=0|1.
# No training is performed; Stage B is not started by this launcher.
# =============================================================================
set -euo pipefail

REPO="${REPO:-/data3/luqi/yxing/stereo_PhysicalAttack}"
PY="${PY:-/data3/luqi/yxing/conda_env/dpa/bin/python}"
GPU="${GPU:-0}"
MIN_FREE_MIB="${MIN_FREE_MIB:-22000}"
OUT_ROOT="${OUT_ROOT:-$REPO/results/temporal/scale_multiplex/oc_route/stage_a}"
CFG="${CFG:-$REPO/src/config/temporal/deeppruner.py}"
DATA="${DATA:-/data3/luqi/yxing/dataset/Virtual_KITTI2}"
CHECKPOINT="${CHECKPOINT:-$REPO/src/model/_checkpoints/DeepPruner-best-kitti.tar}"
MASK="${MASK:-$REPO/assets/masks/scene18_frame296_som_id5_mask.jpg.png}"
MODE="${MODE:-all}"
FORCE="${FORCE:-0}"
ENTRY="$REPO/experiments/probes/scale_multiplex/oc_route/d2_oc_stage_a.py"
SELFTEST="$REPO/experiments/probes/scale_multiplex/oc_route/d2_oc_stage_a_selftest.py"

log() { printf '==> %s\n' "$*"; }
die() { printf '!! %s\n' "$*" >&2; exit 1; }

case "$MODE" in
  anchor-audit|all|prepare|eval-b0|eval-anchors|report) ;;
  *) die "unknown MODE=$MODE" ;;
esac

cd "$REPO"
[ -f "$ENTRY" ] || die "missing runner: $ENTRY"
[ -f "$SELFTEST" ] || die "missing selftest: $SELFTEST"
mkdir -p "$OUT_ROOT/logs"

if [ "$MODE" != "anchor-audit" ]; then
  [ -f "$CFG" ] && [ -f "$CHECKPOINT" ] && [ -f "$MASK" ] && [ -d "$DATA" ] \
    || die "missing config/checkpoint/mask/dataset: CFG=$CFG CHECKPOINT=$CHECKPOINT MASK=$MASK DATA=$DATA"
fi

# Same faithful deterministic forward environment as the archived Stage 1 / Route 1b reports.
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

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' ' | head -1
}
check_gpu() {
  local fr
  fr="$(free_mib "$GPU" || true)"
  case "$fr" in ''|*[!0-9]*) die "cannot read memory.free for GPU $GPU" ;; esac
  log "GPU $GPU memory.free=${fr} MiB (need >= ${MIN_FREE_MIB} MiB)"
  [ "$fr" -ge "$MIN_FREE_MIB" ] || die "GPU $GPU free=${fr} MiB < ${MIN_FREE_MIB} MiB"
}

run_verify() {
  log "CPU self-tests"
  "$PY" "$SELFTEST" >"$OUT_ROOT/logs/selftest.log" 2>&1 || { tail -80 "$OUT_ROOT/logs/selftest.log" >&2; die "selftests failed"; }
  tail -2 "$OUT_ROOT/logs/selftest.log"
}

run_anchor_audit() {
  log "anchor-audit (CPU)"
  "$PY" "$ENTRY" --mode anchor-audit --outdir "$OUT_ROOT" \
    >"$OUT_ROOT/logs/anchor_audit.log" 2>&1 || { tail -80 "$OUT_ROOT/logs/anchor_audit.log" >&2; die "anchor-audit failed"; }
  tail -12 "$OUT_ROOT/logs/anchor_audit.log"
}

run_prepare() {
  local logf="$OUT_ROOT/logs/prepare.log"
  log "prepare: far operator + rank/nullspace + projections -> $OUT_ROOT"
  set +e
  "${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ENTRY" \
    --mode prepare --outdir "$OUT_ROOT" --cfg "$CFG" --set "${COMMON[@]}" \
    >"$logf" 2>&1
  local rc=$?
  set -e
  if [ "$rc" -ne 0 ] || grep -q "Traceback" "$logf"; then
    tail -120 "$logf" >&2; die "prepare failed (rc=$rc)"
  fi
  grep -E '^==> (operator|projector|projected|prepare complete)' "$logf" | tail -12
}

run_eval_b0() {
  check_gpu
  local logf="$OUT_ROOT/logs/eval_b0.log"
  log "eval b0: anchors/controls + full B0 tolerance ladder"
  local force=()
  [ "$FORCE" = "1" ] && force=(--force)
  set +e
  "${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ENTRY" \
    --mode eval --phase b0 --outdir "$OUT_ROOT" --cfg "$CFG" --set "${COMMON[@]}" \
    "${force[@]}" >"$logf" 2>&1
  local rc=$?
  set -e
  if [ "$rc" -ne 0 ] || grep -q "Traceback" "$logf"; then
    tail -120 "$logf" >&2; die "eval b0 failed (rc=$rc)"
  fi
  tail -6 "$logf"
}

run_eval_anchors() {
  check_gpu
  local setting
  setting="$("$PY" - "$OUT_ROOT" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1]) / "freeze.json"
if not p.exists():
    print("")
    raise SystemExit(0)
j = json.loads(p.read_text())
print(j.get("setting") or "")
PY
)"
  if [ -z "$setting" ]; then
    log "no frozen setting (no technically viable B0 candidate); skipping eval-anchors"
    return 0
  fi
  local logf="$OUT_ROOT/logs/eval_anchors.log"
  log "eval anchors (R140/R210) at frozen setting=$setting"
  local force=()
  [ "$FORCE" = "1" ] && force=(--force)
  set +e
  "${BASE_ENV[@]}" CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ENTRY" \
    --mode eval --phase anchors --frozen-setting "$setting" \
    --outdir "$OUT_ROOT" --cfg "$CFG" --set "${COMMON[@]}" "${force[@]}" \
    >"$logf" 2>&1
  local rc=$?
  set -e
  if [ "$rc" -ne 0 ] || grep -q "Traceback" "$logf"; then
    tail -120 "$logf" >&2; die "eval anchors failed (rc=$rc)"
  fi
  tail -6 "$logf"
}

run_report() {
  local logf="$OUT_ROOT/logs/report.log"
  log "report (CPU)"
  set +e
  "$PY" "$ENTRY" --mode report --outdir "$OUT_ROOT" >"$logf" 2>&1
  local rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    tail -120 "$logf" >&2; die "report failed (rc=$rc)"
  fi
  tail -30 "$logf"
}

case "$MODE" in
  anchor-audit)
    run_anchor_audit
    ;;
  prepare)
    run_verify
    run_prepare
    ;;
  eval-b0)
    run_eval_b0
    ;;
  eval-anchors)
    run_eval_anchors
    ;;
  report)
    run_report
    ;;
  all)
    run_verify
    run_prepare
    run_eval_b0
    run_report
    # Stop before the anchor branch if harness parity failed or there is no technical freeze.
    DECISION="$("$PY" - "$OUT_ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
v = json.loads((root / "report" / "verdicts.json").read_text())
fz = json.loads((root / "freeze.json").read_text())
if not v.get("parity_ok"):
    print("STOP_PARITY")
elif fz.get("status") == "no_technical_viable" or not fz.get("setting"):
    print("STOP_NO_TECH")
else:
    print("CONTINUE")
PY
)"
    if [ "$DECISION" != "CONTINUE" ]; then
      log "Stage A stops before anchor branch: $DECISION (see $OUT_ROOT/report/report.txt)"
      log "Stage A is not a GO; no training was started."
      exit 0
    fi
    run_eval_anchors
    run_report
    log "Stage A forward audit complete. Visual review is still required before any Stage B work."
    log "Report: $OUT_ROOT/report/report.txt"
    log "Contact sheets: $OUT_ROOT/contact_sheets/"
    log "Visual review template: $OUT_ROOT/report/visual_review_template.json"
    ;;
esac
