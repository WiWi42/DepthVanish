# -*- encoding: utf-8 -*-
"""Local self-test for the frozen Probe B fresh-seed confirmation configuration.

Run from the repository root:

    PYTHONPATH=src python experiments/probes/scale_multiplex/d2_scale_multiplex/d2_stage1_confirm_selftest.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from utils import d2_stage1_steps as S  # noqa: E402


def main() -> int:
    print("D2 Stage 1 Probe B confirmation config self-test")

    assert S.BASE_EVAL_SEEDS == (0, 1, 2, 3, 4)
    assert S.CONFIRM_EVAL_SEEDS == (5, 6, 7, 8, 9)
    assert not (set(S.BASE_EVAL_SEEDS) & set(S.CONFIRM_EVAL_SEEDS))
    assert S.STEP_EVAL_SEEDS["step0"] == S.BASE_EVAL_SEEDS
    assert S.STEP_EVAL_SEEDS["probe_a"] == S.BASE_EVAL_SEEDS
    assert S.STEP_EVAL_SEEDS["probe_b_g2"] == S.BASE_EVAL_SEEDS
    assert S.STEP_EVAL_SEEDS["probe_b_confirm"] == S.CONFIRM_EVAL_SEEDS
    print("  seed mapping: base 0..4, confirmation 5..9, disjoint: PASS")

    labels = S.PROBE_B_CONFIRM_LABELS
    assert len(labels) == 10 and len(set(labels)) == 10, labels
    assert labels[0] == "B0_zero", labels
    prim = set(S.PROBE_B_CONFIRM_PRIMARY_LABELS)
    assert prim == {"FULL1__g2_graft_s0.50", "FULL1__g2_graft_s1.00"}, prim
    assert prim <= set(labels)
    print(f"  pre-registered conditions={len(labels)}, primary={sorted(prim)}: PASS")

    for step, rel in S.SETTINGS_DOC.items():
        p = ROOT / rel
        assert p.exists(), (step, p)
    print("  settings-doc mapping exists: PASS")

    probe_b_conditions = (ROOT / "results/temporal/scale_multiplex/D2/stage1/probe_b_g2/"
                          "conditions.csv")
    if probe_b_conditions.exists():
        rows = {r["condition"]: r for r in csv.DictReader(probe_b_conditions.open())}
        missing = [label for label in labels if label not in rows]
        assert not missing, missing
        assert rows["B0_zero"]["group"] == "anchor"
        assert rows["FULL1__g2_graft_s0.50"]["group"] == "graft_g2"
        assert rows["FULL1__g2_random_s0.50"]["group"] == "random_g2"
        assert rows["CHECKER__g2_s1.00"]["group"] == "structured_g2"
        assert rows["HSTRIPE__g2_s1.00"]["group"] == "structured_g2"
        print("  all 10 labels exist in Probe B boards with expected roles: PASS")
    else:
        print("  Probe B conditions.csv not present locally; label/role check skipped")

    print("\nD2 Stage 1 confirmation config self-test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
