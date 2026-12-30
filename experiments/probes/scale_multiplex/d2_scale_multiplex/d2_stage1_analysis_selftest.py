# -*- encoding: utf-8 -*-
"""Local pure-NumPy self-test for Stage 1 summarisation/screening logic.

Run from the repository root:

    PYTHONPATH=src python experiments/probes/scale_multiplex/d2_scale_multiplex/d2_stage1_analysis_selftest.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from utils import d2_stage1_analysis as A  # noqa: E402


def make_rows(cond: str, far_override=None, mid_override=None, near_override=None):
    rows = []
    for f in range(270, 307):
        band = A.band_of_frame(f)
        split = A.split_of_frame(f)
        if band == "far":
            supp = 0.44
        elif band == "mid":
            supp = 0.40
        elif band == "near":
            supp = 0.62
        else:
            supp = 0.0
        if far_override and f in far_override:
            supp = far_override[f]
        if mid_override and f in mid_override:
            supp = mid_override[f]
        if near_override and f in near_override:
            supp = near_override[f]
        row = dict(condition=cond, frame=f, band=band, split=split, suppression=supp)
        # Small per-seed perturbations so seed-summary plumbing is exercised; mean is preserved.
        for k in range(10):
            # Mean-preserving perturbations for both the base seeds (0..4) and the confirmation
            # seeds (5..9), so seed-summary plumbing can be tested for either seed list.
            row[f"suppression_s{k}"] = supp + ((k % 5) - 2) * 0.001
        rows.append(row)
    return rows


def main() -> int:
    print("D2 Stage 1 analysis self-test")
    rows = []
    rows += make_rows("B0_zero", mid_override={297: 0.05, 298: 0.05, 300: 0.05, 293: 0.05, 294: 0.05})
    rows += make_rows(
        "SRC__graft_g1g2_s0.50",
        mid_override={297: 0.17, 298: 0.10, 300: 0.08, 293: 0.05, 294: 0.05,
                      286: 0.42, 287: 0.42, 288: 0.42, 289: 0.42, 290: 0.42,
                      295: 0.42, 296: 0.42, 299: 0.42, 291: 0.42, 292: 0.42},
    )
    rows += make_rows(
        "SRC__random_g1g2_s0.50",
        mid_override={297: 0.05, 298: 0.05, 300: 0.05, 293: 0.05, 294: 0.05},
    )
    rows += make_rows(
        "SRC__graft_g1_s0.50",
        mid_override={297: 0.17, 298: 0.10, 300: 0.08, 293: 0.05, 294: 0.05,
                      286: 0.42, 287: 0.42, 288: 0.42, 289: 0.42, 290: 0.42,
                      295: 0.42, 296: 0.42, 299: 0.42, 291: 0.42, 292: 0.42},
    )
    rows += make_rows(
        "SRC__graft_g1g2_s0.50_leak",
        far_override={270: 0.28},
        mid_override={297: 0.17, 298: 0.10, 300: 0.08, 293: 0.05, 294: 0.05,
                      286: 0.42, 287: 0.42, 288: 0.42, 289: 0.42, 290: 0.42,
                      295: 0.42, 296: 0.42, 299: 0.42, 291: 0.42, 292: 0.42},
    )
    rows += make_rows(
        "G2SRC__g2_graft_s0.50",
        mid_override={297: 0.17, 298: 0.10, 300: 0.08, 293: 0.05, 294: 0.05,
                      286: 0.42, 287: 0.42, 288: 0.42, 289: 0.42, 290: 0.42,
                      295: 0.42, 296: 0.42, 299: 0.42, 291: 0.42, 292: 0.42},
    )
    rows += make_rows(
        "G2SRC__g2_random_s0.50",
        mid_override={297: 0.05, 298: 0.05, 300: 0.05, 293: 0.05, 294: 0.05},
    )
    summary = A.build_summary(rows)
    cond = {r["condition"]: r for r in A.build_condition_summaries(rows, summary)}
    meta = {
        "B0_zero": dict(group="anchor", source="B0", scale=0.0),
        "SRC__graft_g1g2_s0.50": dict(group="graft_g1g2", source="SRC", scale=0.50),
        "SRC__random_g1g2_s0.50": dict(group="random_control", source="SRC", scale=0.50),
        "SRC__graft_g1_s0.50": dict(group="graft_g1", source="SRC", scale=0.50),
        "SRC__graft_g1g2_s0.50_leak": dict(group="graft_g1g2", source="SRC", scale=0.50),
        "G2SRC__g2_graft_s0.50": dict(group="graft_g2", source="G2SRC", scale=0.50),
        "G2SRC__g2_random_s0.50": dict(group="random_g2", source="G2SRC", scale=0.50),
    }
    A.add_specificity(list(cond.values()), meta)

    b0 = cond["B0_zero"]
    assert abs(b0["train_overall_c03"] - 26 / 29) < 1e-12, b0
    assert b0["far_clean"] == 1 and b0["mid_gain_ok"] == 0 and b0["positive_raw"] == 0
    print(f"  B0: train c03={b0['train_overall_c03']:.4f} mid_mean={b0['train_mid_mean']:+.4f}")

    good = cond["SRC__graft_g1g2_s0.50"]
    assert good["far_guard_pass"] == 1 and good["far_clean"] == 1, good
    assert good["mid_mean_gain"] >= 0.02 and good["max_failing_mid_gain"] >= 0.10, good
    assert good["overall_ok"] == 1 and good["positive_raw"] == 1, good
    assert good["specific_positive"] == 1, good
    assert good["far_preserved"] == 1 and good["far_preserved_window"] == 1, good
    print(f"  graft good: mid_gain={good['mid_mean_gain']:+.4f} "
          f"max_fail_gain={good['max_failing_mid_gain']:+.4f} positive_raw=1 specific=1")

    rnd = cond["SRC__random_g1g2_s0.50"]
    assert rnd["positive_raw"] == 0 and rnd["specific_positive"] == "", rnd
    print(f"  random: mid_gain={rnd['mid_mean_gain']:+.4f} positive_raw=0")

    g1 = cond["SRC__graft_g1_s0.50"]
    assert g1["positive_raw"] == 1 and g1["specific_positive"] == "pending", g1
    print("  g1-only positive: specificity correctly marked pending")

    leak = cond["SRC__graft_g1g2_s0.50_leak"]
    assert leak["far_guard_pass"] == 1 and leak["far_clean"] == 0, leak
    assert leak["positive_raw"] == 0, leak
    assert leak["far_preserved"] == 0 and leak["far_preserved_window"] == 0, leak
    print("  one-far-frame-loss: guard passes but far_clean=0, positive_raw=0")

    g2 = cond["G2SRC__g2_graft_s0.50"]
    assert g2["positive_raw"] == 1 and g2["specific_positive"] == 1, g2
    print("  G2-only graft positive: paired random control specificity=1")

    # Strict far guard failure must also fail clean.
    rows2 = make_rows("B0_zero", mid_override={297: 0.05, 298: 0.05, 300: 0.05, 293: 0.05, 294: 0.05})
    rows2 += make_rows("X__graft_g1g2_s0.50", far_override={270: 0.20},
                       mid_override={297: 0.17, 298: 0.10, 300: 0.08, 293: 0.05, 294: 0.05,
                                     286: 0.42, 287: 0.42, 288: 0.42, 289: 0.42, 290: 0.42,
                                     295: 0.42, 296: 0.42, 299: 0.42, 291: 0.42, 292: 0.42})
    s2 = A.build_summary(rows2)
    c2 = {r["condition"]: r for r in A.build_condition_summaries(rows2, s2)}
    assert c2["X__graft_g1g2_s0.50"]["far_guard_pass"] == 0
    assert c2["X__graft_g1g2_s0.50"]["positive_raw"] == 0
    print("  far guard failure: far_guard_pass=0, positive_raw=0")

    seed_summary = A.build_seed_summary(rows, (0, 1, 2, 3, 4))
    seed0 = A.summary_for_seed(seed_summary, 0)
    avg_rows = A.build_summary(rows)
    assert len(seed0) == len(avg_rows)
    b0_seed0 = next(r for r in seed0 if r["condition"] == "B0_zero"
                    and r["split"] == "train" and r["band"] == "overall")
    b0_avg = next(r for r in avg_rows if r["condition"] == "B0_zero"
                  and r["split"] == "train" and r["band"] == "overall")
    assert abs(b0_seed0["mean"] - (b0_avg["mean"] - 0.002)) < 1e-12
    print("  seed summary / seed0 view: PASS")

    seed_summary_confirm = A.build_seed_summary(rows, (5, 6, 7, 8, 9))
    assert {int(r["seed"]) for r in seed_summary_confirm} == {5, 6, 7, 8, 9}
    seed5 = A.summary_for_seed(seed_summary_confirm, 5)
    assert len(seed5) == len(avg_rows)
    b0_seed5 = next(r for r in seed5 if r["condition"] == "B0_zero"
                    and r["split"] == "train" and r["band"] == "overall")
    assert abs(b0_seed5["mean"] - (b0_avg["mean"] - 0.002)) < 1e-12
    print("  confirmation seed summary / seed5 view (seeds 5..9): PASS")

    print("\nD2 Stage 1 analysis self-test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
