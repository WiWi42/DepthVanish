# Stage A implementation record

**Status (2026-12-31).** Stage A CPU core, self-tests, local anchor audit and server runner are
implemented. **The actual far-observation operator (needs deployment geometry/dataset) and the
five-seed victim forward evaluation have not been run yet**; those steps require the server
dataset and GPU. No training was performed, and Stage B was not started.

Protocol: [`protocol.md`](protocol.md). Design: [`../observation_consistency_design.md`](../observation_consistency_design.md).
Anchor/decision index: [`../README.md`](../README.md).

---

## 1. Code

| file | role |
|---|---|
| [`src/utils/d2_oc.py`](../../../../src/utils/d2_oc.py) | pure-NumPy core: target panel, Gram-eigenvalue rank/nullspace audit (full 32×45 + 16×18/8×9 diagnostic subspaces), `FarProjector` tolerance/exact projection with box handling, per-frame/view/8×9-coarse-cell residual batch |
| [`src/utils/d2_stage1_sampling.py`](../../../../src/utils/d2_stage1_sampling.py) | archived Probe C sampling operator; extended backward-compatibly with optional `return_meta=True` for footprint-centre/coarse-cell diagnostics (`block=1` native far pixels is the Stage A operator) |
| [`experiments/probes/scale_multiplex/oc_route/d2_oc_stage_a.py`](../../../../experiments/probes/scale_multiplex/oc_route/d2_oc_stage_a.py) | Stage A runner: `anchor-audit`, `prepare`, `eval` (phases `b0` / `anchors` / `all`), `report` |
| [`experiments/probes/scale_multiplex/oc_route/d2_oc_stage_a_selftest.py`](../../../../experiments/probes/scale_multiplex/oc_route/d2_oc_stage_a_selftest.py) | CPU self-tests |
| [`experiments/probes/scale_multiplex/oc_route/launch_d2_oc_stage_a.sh`](../../../../experiments/probes/scale_multiplex/oc_route/launch_d2_oc_stage_a.sh) | server launcher (`anchor-audit` / `prepare` / `eval-b0` / `eval-anchors` / `report` / `all`) |

Key implementation choices, all consistent with the protocol:

- **Native far pixels:** `A_far` uses `block=1`, `area_samples=4`, 12 training far frames × two
  views, fully covered usable interior, 4×4 tiling folded to 32×45. No manual `b×b` pooling.
- **Rank audit on Gram eigenvalues:** `rank_tol` is a relative Gram-eigenvalue threshold,
  default `1e-10` (same effective-rank convention as Probe C); sensitivity ranks at
  `1e-8 / 1e-10 / 1e-12` are saved in `operator_audit.json`. This avoids square-root numerical
  noise inflating rank.
- **Tolerance projection:** ridge projection is used as the minimum-change solution without the
  box; with an active box, alternating projections (clip → tolerance ellipsoid) are run, with a
  final detail-shrink toward the anchor if needed to guarantee feasibility. Reports include
  iteration count, residual RMS/rho, box violation, box-boundary fraction, detail RMS,
  retention, cosine and feasibility.
- **Exact projection:** when the nullspace is non-trivial, alternating projections between the
  affine nullspace and the box give a box-exact candidate with numerical exact-consistency
  residual; when the nullspace is zero, the only exact candidate is the anchor and the exact
  branch is skipped.
- **Coarse-unit diagnostics:** each far-pixel row is assigned to the majority folded 8×9 coarse
  cell of its sub-samples; residual per coarse cell is reported only (not a second constraint).
- **Frozen target panel:** `VSTRIPE-1`, `VSTRIPE-2`, `VSTRIPE-4`, `CHECKER-2`, `RANDOM-2`,
  `RANDOM-PX`, all fixed ±0.40, deterministic seeds. `VSTRIPE-4` is the coarse-scale negative
  control.
- **Anchors:** `B0` r250 primary; `R140` r140 user-requested onset/trade-off anchor; `R210`
  provisional earliest full far-preserved; `R200` baseline check; H r060/P r060 controls.
- **Freeze:** `report` computes the smallest B0 tolerance with at least one technically viable
  target (or exact if non-trivial/viable) and writes `freeze.json`; visual review remains pending.
  `eval --phase anchors` reads that setting and evaluates R140/R210 candidates at the same
  setting. R140 candidates are also reported with the full B0-reference far rule, and are not
  adoption-eligible unless that rule passes.
- **Parity:** report checks B0 and (when present) H r060/P r060 five-seed metrics against the
  archived reports; any failure marks the harness parity gate failed.

---

## 2. Local CPU results

All tests were run from the repository root with the local NumPy Python. No dataset/GPU was
used for these results.

### 2.1 Self-tests

```bash
python experiments/probes/scale_multiplex/oc_route/d2_oc_stage_a_selftest.py
```

Passed:

```text
PASS targets: 6 deterministic +/-0.40 panels
PASS operator rows: block=1 rows=1364 rowsum=1; metadata coarse cells valid
PASS rank audit: synthetic rank=40/nullity=1400; full-rank nullity=0
PASS projection: tolerance alternating/box, exact nullspace, full-rank collapse
PASS batch: rows=5028, per-frame/view/coarse diagnostics consistent
PASS far rules: B0 full rule, leak fails, R140 onset diagnostic separate from B0 adoption
PASS freeze logic: smallest technically viable tolerance selected; far failure skips level
PASS anchors: B0/R140/R200/R210 shape, SHA, 8x9 block-constant
ALL STAGE A SELFTESTS PASS
```

Additional synthetic smoke checks (not a scientific result):

- `prepare` pipeline with a full-rank synthetic Gram: 98 conditions (anchors + controls +
  unprojected + 3 anchors × 6 targets × 5 tolerances), all 90 tolerance projections feasible
  and converged; `report`/freeze/anchor-branch code paths exercised.
- Anchor assets verified: r140/r200/r210/r250 shapes `(32,45)`, SHA-256 matched, within-block
  std ≈ 3e-8 (8×9 block-constant).

### 2.2 Local anchor audit (r140 added)

Output: `results/temporal/scale_multiplex/oc_route/stage_a/anchor_audit/`
(`anchor_audit.csv`, `clarity_audit.csv`, `anchor_audit.txt`, `contact_sheets/`, `boards/`).
A combined comparison sheet for B0/R140/R210 is written to
`contact_sheets/ANCHOR_COMPARISON_B0_R140_R210.png`.

Metrics below are from the **single-seed** D3a `effect.csv` curve plus image-space clarity;
five-seed CRN anchor baselines are produced in the server Stage A report.

| anchor | role | far c03 / mean / min | mid c03 / mean | overall c03 / mean | G0 same / midtone | full edge / HF |
|---|---|---:|---:|---:|---:|---:|
| B0 r250 | primary | 1.000 / .432 / .303 | .727 / .345 | .897 / .439 | .828 / .194 | .032 / .083 |
| **R140** | **user onset** | **.667 / .355 / .207** | .545 / .277 | .690 / .380 | **.669 / .319** | **.056 / .093** |
| R200 | baseline check | .917 / .432 / .290 | .727 / .351 | .862 / .442 | .875 / .097 | .030 / .080 |
| R210 | provisional early far-preserving | 1.000 / .435 / .315 | .545 / .311 | .828 / .426 | .867 / .042 | .032 / .082 |

Reading:

- R140 is the far-effect onset on the single-seed curve: far suppression rises clearly from
  r140; its far c03/mean/min are still below the full far-preserved rule, so it is an
  onset/trade-off anchor rather than a far-safe selection.
- R140 has the lowest G0 same-adjacency (.669) and highest full edge/HF density (.056/.093)
  among these anchors, and the highest G0 midtone fraction (.319); whether that is visually
  clearer (texture patterns vs grey transitions) is for user visual review. The contact sheets
  are in the audit directory.
- R210 has very low G0 midtone fraction (.042) and high same-adjacency (.867), with full
  far-preserved metrics; it is the provisional early far-preserving anchor.
- R200 is the first absolute-guard checkpoint on the single-seed curve but fails the
  B0-relative far c03 and margin-floor clauses; it is a baseline check only.

---

## 3. Server run (pending)

Requirements: the server dataset (`Virtual_KITTI2`), DeepPruner checkpoint and the existing
deployment geometry path. No training; one GPU is sufficient (the eval phase is the long part;
the B0 ladder has ~38 conditions and the anchor branch ~12 conditions at five seeds × 37
frames).

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack
MODE=all GPU=0 bash experiments/probes/scale_multiplex/oc_route/launch_d2_oc_stage_a.sh
```

Expected outputs under `results/temporal/scale_multiplex/oc_route/stage_a/`:

- `operator_audit.json`, `gram.npy`, `geometry_entries.json`, `conditions.csv`,
  `projection.csv`, `residual_stats.csv`, `coarse_residual_maps.npz`,
  `anchor_observation.json`, `clarity_audit.csv`, `units/`, `contact_sheets/`, `boards/`;
- `eval/b0/`, `eval/anchors/` with `per_frame.csv` and condition tables;
- `freeze.json`, `report/` with `report.txt`, `summary.csv`, `candidate_summary.csv`,
  `anchor_summary.csv`, `tolerance_audit.csv`, `anchor_branch.csv`, `verdicts.json`,
  `visual_review_template.json`; a copy of `report.txt` is also written at the outdir root.

The launcher stops before the anchor branch if harness parity fails or if no B0 tolerance level
has a technically viable target. Visual review is required before any Stage B work.

### Notes / limitations

- R140 is evaluated at the B0-frozen tolerance; it is not given a separately tuned tolerance.
- The report's technical freeze is provisional until the user's visual review; a
  `visual_review.json` can be filled from the template and `report` rerun.
- Coarse-cell residuals use the majority folded 8×9 cell of each far-pixel footprint; they are
  diagnostics, not the constraint.
- No physical/print/cross-model claim is made in Stage A.
