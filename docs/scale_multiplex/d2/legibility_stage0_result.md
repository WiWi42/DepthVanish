# Stage 0 result — forward-only clarity audit and K-tone tests

**Status (2026-12-31).** Stage 0 complete; **no training was run**. This note records the result
of protocol v1's forward-only Stage 0. Result directory on the server:
`results/temporal/scale_multiplex/D2/legibility_stage0/` (git-ignored); the key files were
downloaded locally under the same path. Protocol:
[`legibility_stage0_route1_protocol.md`](legibility_stage0_route1_protocol.md) §3.

**Bottom line.** B0 parity passed 9/9 and H/P replicated the old-logic result, so the evaluator
is sound. **All four post-hoc K-tone transforms failed far (and mostly mid).** B0-G0-K2/K3
destroyed the far effect, and H-B1-K2/K3 also lost far (H-B1-K3 retained only partial far/mid).
Stage 0 therefore produces **no clear candidate** and **no S6 initialization**: the default
Route 1b packet still starts from B0 with soft clarity loss, and S6 must be skipped.

---

## 1. Integrity and replication

| check | result |
|---|---|
| B0_zero parity vs Stage 1 expected (seed-0) | **9/9 PASS** |
| H r040 / H r060 | replicate old-logic: far c03 1.000, mid c03 .909; H r060 overall c03 .966, holdout 1.000 |
| P r060 | replicates old-logic far leak: far c03 .917, far min .277, mid c03 .909 |
| shard 0 / shard 1 | completed (37 frames × 5 seeds each; ~188 s per shard) |
| conditions | 8 = B0_zero, H_r040, H_r060, P_r060, B0_G0_K2/K3, H_B1_K2/K3 |
| geometry/eval | 32×45 / N=4 / area4 / DeepPruner / frames 270–306 / five-seed CRN |

The K-tone results are consistent across evaluation seeds (e.g. B0_G0_K2 far c03 0.00 on all
five seeds; H_B1_K3 far c03 .42 and mid c03 .45 on all five seeds), so the failure is not a
single-seed or threshold artifact.

---

## 2. Attack result

Five-seed CRN on the 29 training frames (far 12 / mid 11 / near 6); reference B0_zero.

| condition | far c03 / mean / min | mid c03 / mean | near c03 | overall c03 / mean | holdout c03 | far preserved | positive |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0_zero | 1.000 / .436 / .312 | .727 / .341 | 1.000 | .897 / .438 | .750 | 1 | 0 (reference) |
| H_r040 | 1.000 / .449 / .327 | .909 / .469 | 1.000 | .966 / .493 | 1.000 | 1 | 1 |
| H_r060 | 1.000 / .447 / .325 | .909 / .483 | 1.000 | .966 / .499 | 1.000 | 1 | 1 |
| P_r060 | .917 / .434 / .277 | .909 / .492 | 1.000 | .931 / .499 | 1.000 | 0 | 0 |
| **B0_G0_K2** | **.000 / −.011 / −.020** | .000 / .039 | 1.000 | .207 / .138 | .000 | 0 | 0 |
| **B0_G0_K3** | **.250 / .188 / −.008** | .091 / .058 | .833 | .310 / .214 | .125 | 0 | 0 |
| **H_B1_K2** | **.083 / .057 / −.019** | .182 / .140 | 1.000 | .310 / .194 | .000 | 0 | 0 |
| **H_B1_K3** | **.417 / .231 / .054** | .455 / .236 | 1.000 | .552 / .310 | .375 | 0 | 0 |

Unit for each column: coverage@0.3 / mean suppression / minimum suppression. The far effect is
roughly 1.8× depth at B0/H and 1.3× at H_B1_K3; **none of the transforms is far-safe**.

Per-frame pattern:

- `B0_G0_K2` is essentially negative/zero on every training far frame; near-only effect.
- `B0_G0_K3` reaches far ≥.3 only on frames 275, 276 and 285; it loses far on the earliest
  frames (270–271) and several others; far min is negative. Mid is nearly absent.
- `H_B1_K2` is near-only on most far frames; only a few frames have positive far.
- `H_B1_K3` is the least destructive transform (far c03 .417, mid c03 .455), but far mean .231,
  far min .054 and far c03 .417 are far below the B0/anchor requirement.

**Reading:** S6 (clear-G0 initialization) is **not available**. Neither B0_G0_K2 nor B0_G0_K3 is
far-safe; both lose far and mid. H_B1_K* are not valid substitutes for S6 under the protocol.
The K=3 transform is less destructive than K=2, but still fails far.

---

## 3. Clarity audit and visual review

The full clarity panel is in `clarity_audit.csv`; the contact sheets are in
`contact_sheets/<condition>.png` (G0 8×9, B1 16×18, full board). Summary:

| condition | G0 same / midtone / std | B1 same / midtone / std | full same / midtone / std | G1 energy | visual read |
|---|---|---:|---:|---:|---|
| B0_zero | .828 / .194 / .261 | .919 / .194 / .261 | .967 / .194 / .261 | .000 | grey bars/checker; not clear (as expected) |
| H_r060 | .828 / .194 / .261 | .891 / .156 / .278 | .955 / .157 / .277 | .114 | coarse bars + fine grain; not clear (as expected) |
| P_r060 | .828 / .194 / .261 | .862 / .160 / .280 | .945 / .161 / .281 | .139 | similar, more fine components |
| B0_G0_K2 | .828 / .000 / .217 | .919 / .000 / .217 | .967 / .000 / .217 | .000 | sparse large light bars/blocks; high contrast, but far/mid dead |
| B0_G0_K3 | .882 / .000 / .249 | .945 / .000 / .249 | .978 / .000 / .249 | .000 | adds big grey middle-tone blocks; far/mid fail |
| H_B1_K2 | .780 / .111 / .192 | .834 / .000 / .235 | .929 / .000 / .233 | .325 | sparse light shapes on dark; high contrast, attack dead |
| H_B1_K3 | .836 / .194 / .243 | .913 / .347 / .266 | .964 / .351 / .265 | .154 | clear grey middle bands; far fails |

Notes from the visual review:

- B0/H/P still do not meet the user's clarity bar; this is the expected baseline.
- B0_G0_K2 is sparse, large-block, high contrast; it is more "clustered" than B0 but has no
  fine纹路 and loses attack. B0_G0_K3 has a visibly grey middle level (its k-means middle center
  is −0.153, just outside the `|u| < .15` proxy bin), so `midtone_frac = 0` is misleading; visual
  review is required.
- H_B1_K2 is the most "binary-like" H variant but its G1 energy rose to .325 (vs H .114) and
  the attack is dead near-only. H_B1_K3 has obvious grey middle bands and fails far.
- **No transform is both high-legibility and far/mid effective.** Even the ones that look high
  contrast fail attack; the attack-effective H_r060/B0 remain visually unacceptable.

The clarity panel should be read together with contact sheets; `midtone_frac` at threshold .15
is too narrow for dark-biased K=3 patterns whose middle cluster sits near −.15. Visual review
remains primary.

---

## 4. Stage 0 decision (protocol §3.3)

1. **H-B1-K2/K3:** not attack-positive, not far-safe; **no clear candidate recorded**.
2. **B0-G0-K2/K3:** not far-safe; **no clear G0 anchor recorded; S6 is skipped**.
3. **Clear K-tone boards lose far/mid:** in the current line, the far/mid effect is strongly
   dependent on **continuous-tone G0/B1 values**. Post-hoc cell-level K=2/K=3 quantization is not
   a viable route to clarity.
4. **Proceed with the default Route 1b packet** (R1b main, R1a/C0 controls) starting from B0 with
   the soft clarity loss and far hinge, as frozen in protocol v1. S6 is omitted from the naive
   scan (recorded as skipped; no clear G0 init exists). Route 2a remains the conditional fallback.
5. No training was run; no protocol defaults changed.

The result **does not prove** that a jointly optimized clear far/mid board cannot exist: Stage 0
only tested post-hoc quantization of existing anchors. It does show that clarity cannot be
obtained for free by quantizing the current far-effective boards; Route 1b must co-adapt G0/G1
with the far hinge, and there is a real risk that G0 clarity and far preservation conflict.

---

## 5. Implications for Route 1b

- **Far hinge is essential and may be tight:** G0 quantization alone kills far; if clarity loss
  pushes G0 toward clusters, the far hinge will resist. The default R1b may fail clarity or far;
  this is exactly what the pilot and S1–S10 scan are for.
- **Prefer lower clarity strength / TV-dominant settings early** (S1/S3) if the default is too
  destructive; strong entropy/K-tone is not supported by Stage 0.
- **H_B1_K* is not a pure G1 test:** quantizing B1 changes G0 parent means, so its far loss
  cannot be attributed solely to G1. B0_G0_K* isolates G0 and shows G0 quantization alone is
  destructive.
- **No S6; all other default/scan arms remain as protocol v1.**

---

## 6. Files

- `stage0_report.txt`, `stage0_summary.csv`, `clarity_audit.csv`, `summary.csv`,
  `seed_summary.csv`, `per_frame.csv`, `verdicts.json`, `manifest.json`;
- `contact_sheets/*.png`, `boards/*_full.png`, `units/*.npy`, `shards/`, `logs/`;
- result directory: `results/temporal/scale_multiplex/D2/legibility_stage0/` (git-ignored).

Related:
[`legibility_stage0_route1_protocol.md`](legibility_stage0_route1_protocol.md),
[`legibility_route1b_settings.md`](legibility_route1b_settings.md),
[`../foundations/legibility_and_route_analysis.md`](../foundations/legibility_and_route_analysis.md),
[`../decisions/P2_decision_tree.md`](../decisions/P2_decision_tree.md).
