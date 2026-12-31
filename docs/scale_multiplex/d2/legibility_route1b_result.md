# Route 1b default packet and naive scan — result and postmortem

**Status (2026-12-31).** Default packet **complete and negative for the high-legibility goal**.
The naive scan is **incomplete and aborted**; it is not a result and must not be resumed as-is.
Per user direction, the Route 1b / algebraic-readback scale-multiplex line is **closed and
superseded**: it does not test the intended observation-consistency mechanism. The redesign
proposal is [`../redesign/observation_consistency_design.md`](../redesign/observation_consistency_design.md).

Result directory (downloaded locally):
`results/temporal/scale_multiplex/D2/legibility_route1b/`.

---

## 1. Integrity of the default report

- Six evaluation shards completed; report covers 22 conditions = 4 controls + 3 arms × 6
  checkpoints.
- B0 parity against Stage 1 expected values: **9/9 PASS**.
- Controls replicate the archived old-logic result: H r040 / H r060 far c03 1.000, mid c03 .909;
  P r060 far leak (far c03 .917, far min .277).
- Every arm checkpoint passed readback/calibration validation in prepare; no harness error was
  found. The default result is therefore a real negative result for what was actually trained.

---

## 2. Default packet result

Primary five-seed CRN metrics on training frames (far / mid / overall) and holdout:

| arm | status | far c03 / mean / min | mid c03 / mean | overall c03 / mean | holdout c03 / mean |
|---|---|---|---:|---:|---:|
| B0_zero | reference | 1.000 / .436 / .312 | .727 / .341 | .897 / .438 | .750 / .352 |
| H_r040 | old-logic control | 1.000 / .449 / .327 | .909 / .469 | .966 / .493 | 1.000 / .460 |
| H_r060 | old-logic selected control | 1.000 / .447 / .325 | .909 / .483 | .966 / .499 | 1.000 / .458 |
| P_r060 | far-leak control | .917 / .434 / .277 | .909 / .492 | .931 / .499 | 1.000 / .459 |
| **R1b** | trainable G0+G1, 4% clarity | **.917 / .440–.449 / .254–.285** | .727 / .361–.390 | **.862 / .442–.458** | .750 / .351–.388 |
| **R1a** | frozen G0, fine-only clarity 1.4% | **1.000 / .443–.448 / .314–.321** (r020–r060) | .727–.909 / .449–.494 | **.897–.966 / .486–.506** | 1.000 / .452–.462 |
| **C0** | trainable G0+G1, clarity off | **.917 / .437–.446 / .254–.289** | .727 / .366–.427 (.909 at r060) | **.862–.931 / .445–.499** | .750–1.000 / .352–.482 |

Key facts:

- **R1b: no feasible checkpoint.** Every checkpoint loses far coverage (far c03 .917 vs B0 1.000)
  and overall coverage (.862 vs B0 .897). Far frame 270 drops from ~.31 to ~.28. The far hinge was
  active in many rounds (up to 7/12 far frames early, 1–4/12 later), but did not preserve far.
  G0 drift from B0 grew from .085 at r010 to **.448** at r060 (almost the entire [-.5, .5] range).
- **C0: no feasible checkpoint.** Even without clarity loss, trainable G0+G1 loses far
  (far c03 .917; minimum .254–.289); G0 drift reached .265 at r060. The r060 attack metrics are
  otherwise strong (mid c03 .909, overall c03 .931) but far is not safe. This shows that G0
  co-adaptation itself, not the clarity loss, is what breaks far in the current trainer.
- **R1a: far-safe and mid-positive.** From r020 onward, far is 1.000 / ~.446 / .314–.321,
  overall .966 / ~.505, holdout 1.000. The attack-primary is r040: mid mean +.153, mid c03 +2
  frames, failing-mid max +.399. This is a positive old-style attack result, but:
  - G0 is unchanged from B0 (G0 drift 0.000; G0 same/midtone/std .828/.194/.261);
  - the coarse grey bar/checker layout is untouched;
  - full-board midtone fraction remains .182, G1 energy share .089, edge density .058;
  - contact sheet `R1a_r040.png` still shows grey bars with fine grain; it is **not** high
    legibility and is not a clarity witness.
- **R1b clarity effect is real but insufficient.** At r060, R1b G0 midtone fraction fell .194→.083
  and full midtone .151→.107; G1 energy share rose .021→.148. Compared with C0 r060, R1b has
  lower G0/full midtone (.083 vs .097; .107 vs .136). Visually, R1b still shows large grey areas
  plus fine speckle; no clear纹路 / clustered high-contrast layout. Both R1b and C0 fail far, so
  the clarity effect did not produce a feasible board.

Visual review (performed on the downloaded contact sheets):

- **R1b**: coarse cells become somewhat more extreme, but the full board remains grey blocks with
  fine grain; not high legibility.
- **R1a**: coarse layout unchanged B0 grey bars; fine-layer cleaning reduces grain slightly but
  does not make the board clear.
- **C0**: similar grey blocks and fine grain, no clarity pass.
- **No arm has a user-visual-clarity-pass checkpoint.** The report correctly kept all checkpoints
  pending; no legibility selection or positive legibility verdict is possible.

Conclusion for the default packet: **negative for the high-legibility goal.** The only feasible
arm (R1a) confirms that freezing G0 preserves far and 1.4% fine-layer clarity slightly improves
attack over H; it cannot fix the coarse grey layout.

---

## 3. Naive scan: incomplete and not reportable

No `report_scan` was produced (only `report_scan/logs/` exists). Scan run status:

| arm | rounds completed | process outcome | notes |
|---|---:|---|---|
| S1 | 60/60 artifacts | exit 143 (terminated by scheduler cleanup) | training reached round 60; not formally verified |
| S2 | 60/60 | exit 134 after `OPTIMIZATION COMPLETE` (`terminate called without an active exception`) | its nonzero exit triggered fail-fast cleanup of siblings |
| S3 | 40/60 | exit 143 | killed by cleanup |
| S4 | 40/60 | exit 143 | killed by cleanup |
| S5 | 60/60 | exit 0 | completed |
| S7 | 60/120 | exit 143 | killed by cleanup |
| S8 | 0/60 | exit 143 | killed during setup/render |
| S9, S10 | not started | — | never launched |

Operational cause: S2 completed training and wrote all artifacts, then aborted during process
teardown (exit 134). The launcher's dynamic scheduler treated the nonzero exit as a failure and
its trap killed all other running arms. This is a launcher fail-fast bug, not a training result.
S1/S3/S4/S7/S8 were killed while making progress; S9/S10 were never launched.

Available partial scan artifacts (S1 r060, S2 r060, S3 r040, S4 r040, S5 r060, S7 r060):

- all have large G0 drift (.29–.52) and still grey/grainy contact sheets;
- S1/S2/S5 training-time metrics show far coverage .9375 or lower, not the five-seed CRN result;
- these are incomplete and cannot be compared as a scan. They were not turned into a report.

**Scan decision:** do not resume or report the Route 1b scan as-is. It belongs to the superseded
line; the remaining compute should go to the new observation-consistency design.

---

## 4. Interpretation: why this is not a test of the intended mechanism

The current Route 1b trainer enforces:

1. exact algebraic parent readback: the area-weighted average of the four fine cells in each
   coarse cell equals the coarse value;
2. a far hinge on the 12 far frames relative to B0 (tolerance 0.005);
3. a soft cell-level clarity loss.

It does **not** compute a camera far-observation operator and does not constrain the far-sampled
image or coarse result to remain unchanged. The algebraic block mean is a design-grid constraint;
the far hinge is a one-sided response penalty, not observation invariance. Evidence that these
are different:

- Old-logic P has exact coarse readback and still leaks far; H needs a hinge active in 58/60
  rounds.
- Stage 1 Probe C (actual far observation operator; 2×2 far-pixel blocks, area4, 12 far frames,
  both views, tolerance 0.50) showed block-mean inheritance alone can still leak far, and even
  actual-far tolerance only partially recovered the window.
- Current R1b/C0 fail far despite exact readback and hinge; R1a only survives by freezing G0.

Therefore:

- The default failure is **negative for the algebraic surrogate** (G0/G1 block-mean readback +
  far hinge + clarity), not a refutation of the observation-consistency idea.
- The current line is closed as a scale-multiplex mechanism test. B0/H/P assets, the evaluator,
  geometry/rendering code, and the Stage 1 far-observation operator remain useful infrastructure.
- The redesign is specified as a separate draft:
  [`../redesign/observation_consistency_design.md`](../redesign/observation_consistency_design.md).

---

## 5. Files

- `report_default/report.txt`, `arm_summary.csv`, `condition_summary.csv`, `controls_summary.csv`,
  `clarity_audit.csv`, `verdicts.json`, `manifest.json`, `per_frame.csv`, `seed_summary.csv`;
- `report_default/contact_sheets/arms/{R1b,R1a,C0}.png` and per-condition sheets;
- `runs/{R1b,R1a,C0,S1..S8}` — training artifacts; S9/S10 absent;
- `runs/logs/*.log`, `*.done`, `*.pid` — scan failure evidence;
- this document and [the redesign draft](../redesign/observation_consistency_design.md).

Related: [legibility_route1b_settings.md](legibility_route1b_settings.md) (archived),
[legibility_stage0_route1_protocol.md](legibility_stage0_route1_protocol.md) (archived),
[Stage 1 Probe C settings](stage1/03f_probe_c_settings.md),
[old-logic H/P](oldlogic_coarse_anchored_refinement.md).
