# -*- encoding: utf-8 -*-
"""Local self-test for the frozen Probe B-amend configuration.

Run from the repository root:

    PYTHONPATH=src python experiments/probes/scale_multiplex/d2_scale_multiplex/d2_stage1_amend_selftest.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from utils import d2_stage1_boards as B  # noqa: E402
from utils import d2_stage1_steps as S  # noqa: E402


def main() -> int:
    print("D2 Stage 1 Probe B-amend config self-test")

    assert S.STEP_EVAL_SEEDS["probe_b_amend"] == S.BASE_EVAL_SEEDS == (0, 1, 2, 3, 4)
    assert S.PROBE_B_AMEND_PATTERNS == B.G0_MICROTEXTURE_KINDS
    assert len(S.PROBE_B_AMEND_PATTERNS) == 6
    assert len(S.PROBE_B_AMEND_LABELS) == 8 and len(set(S.PROBE_B_AMEND_LABELS)) == 8
    assert S.PROBE_B_AMEND_LABELS[0] == "B0_zero"
    assert S.PROBE_B_AMEND_LABELS[-1] == S.PROBE_B_AMEND_REFERENCE_LABEL
    org = set(S.PROBE_B_AMEND_ORGANIZATION_LABELS)
    assert len(org) == 5
    assert org == {f"G0MICRO__{p}" for p in S.PROBE_B_AMEND_PATTERNS if p != "random"}
    assert S.PROBE_B_AMEND_CONTROL_LABEL == "G0MICRO__random"
    assert org | {S.PROBE_B_AMEND_CONTROL_LABEL, S.PROBE_B_AMEND_REFERENCE_LABEL} | {"B0_zero"} \
        == set(S.PROBE_B_AMEND_LABELS)
    print("  seed/eval mapping, labels, organization/control/reference split: PASS")

    doc = ROOT / S.SETTINGS_DOC["probe_b_amend"]
    assert doc.exists(), doc
    print("  settings-doc mapping exists: PASS")

    probe_b_conditions = (ROOT / "results/temporal/scale_multiplex/D2/stage1/probe_b_g2/"
                          "conditions.csv")
    if probe_b_conditions.exists():
        rows = {r["condition"]: r for r in csv.DictReader(probe_b_conditions.open())}
        for bridge in ("CHECKER__g2_s1.00", "HSTRIPE__g2_s1.00", "FULL1__g2_graft_s1.00"):
            assert bridge in rows, bridge
        print("  Probe B bridge/reference labels present in Probe B board set: PASS")
    else:
        print("  Probe B conditions.csv not present locally; bridge label check skipped")

    print("\nD2 Stage 1 Probe B-amend config self-test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
