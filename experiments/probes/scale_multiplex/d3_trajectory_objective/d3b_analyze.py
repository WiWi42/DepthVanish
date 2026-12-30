#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""D3b analysis: onset-aware delayed cosine vs same-seed D3a constant-lr baselines.

D3b runs use `lr_schedule=delayed_cosine`: lr stays at 0.1 through the far
onset, then cosine-decays to 0.01 at round 300.  The onset is taken from the
same-seed D3a trajectory (first of two consecutive checkpoints with far
coverage@0.3 >= 0.75):

  const   seed2024: r140   const   seed4: r220
  deficit seed2024: r130   deficit seed4: r150

The key correctness check is the prefix: every effect.csv row through
`lr_decay_start` must be byte-equivalent to the same-seed D3a baseline.
After the onset the two runs are allowed (and expected) to differ.

Usage:
  python experiments/probes/scale_multiplex/d3_trajectory_objective/d3b_analyze.py
  python experiments/probes/scale_multiplex/d3_trajectory_objective/d3b_analyze.py \
      --d3a-dir results/temporal/scale_multiplex/D3a_strict \
      --d3b-dir results/temporal/scale_multiplex/D3b_strict
"""

import argparse
import csv
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from d3_analyze import (  # noqa: E402
    band_metrics,
    checkpoint_metrics,
    load_effect,
    select_checkpoint,
    stability,
    verdict,
)


ROOT = SCRIPT_DIR.parents[3]
DEFAULT_A = ROOT / "results/temporal/scale_multiplex/D3a_strict"
DEFAULT_B = ROOT / "results/temporal/scale_multiplex/D3b_strict"

PAIRS = {
    "d3b_const_s2024": "d3as_const_s2024",
    "d3b_const_s4": "d3as_const_s4",
    "d3b_deficit_s2024": "d3as_deficit_s2024",
    "d3b_deficit_s4": "d3as_deficit_s4",
}


def all_rows(run_dir):
    with open(run_dir / "effect.csv", newline="") as f:
        return list(csv.DictReader(f))


def far_c03_by_round(rows):
    by = {}
    for r in rows:
        if 270 <= int(r["frame"]) <= 285:
            by.setdefault(int(r["round"]), []).append(float(r["suppression"]))
    return {rnd: sum(x >= 0.3 for x in v) / len(v) for rnd, v in by.items()}


def onset_from_baseline(rows):
    """First of two consecutive checkpoints with far c03 >= 0.75."""
    c = far_c03_by_round(rows)
    rounds = sorted(c)
    for a, b in zip(rounds, rounds[1:]):
        if c[a] >= 0.75 and c[b] >= 0.75:
            return a
    return None


def prefix_check(base_rows, new_rows, start):
    """Compare all effect.csv columns for rounds <= start."""
    b = {(int(r["round"]), int(r["frame"])): r for r in base_rows}
    n = {(int(r["round"]), int(r["frame"])): r for r in new_rows}
    keys = sorted(k for k in b if k[0] <= start)
    keys_n = sorted(k for k in n if k[0] <= start)
    if keys != keys_n:
        return False, "row keys differ in prefix (len %d vs %d)" % (len(keys), len(keys_n))
    bad = []
    for k in keys:
        x, y = b[k], n[k]
        if x != y:
            cols = sorted(set(x) | set(y))
            diff = [c for c in cols if x.get(c) != y.get(c)]
            bad.append((k, diff[:8]))
            if len(bad) >= 5:
                break
    if bad:
        return False, "prefix differs at %d+ rows; first: %s" % (len(bad), bad[0])
    return True, "%d frames x %d rounds match exactly" % (
        37, len({k[0] for k in keys}))


def max_abs_delta_after(base_rows, new_rows, start):
    b = {(int(r["round"]), int(r["frame"])): float(r["suppression"]) for r in base_rows}
    n = {(int(r["round"]), int(r["frame"])): float(r["suppression"]) for r in new_rows}
    vals = [abs(b[k] - n[k]) for k in b if k[0] > start and k in n]
    return max(vals) if vals else 0.0


def analyze(run_dir):
    rows = load_effect(run_dir)
    per = checkpoint_metrics(rows)
    rnd, feasible = select_checkpoint(per)
    sel = per[rnd]
    st = stability(per)
    return dict(rnd=rnd, feasible=feasible, sel=sel, st=st, ver=verdict(sel))


def fmt_band(m):
    return "c03=%.3f min=%+.3f mean=%+.3f c05=%.3f" % (
        m["c03"], m["mn"], m["mean"], m["c05"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d3a-dir", default=str(DEFAULT_A))
    ap.add_argument("--d3b-dir", default=str(DEFAULT_B))
    ap.add_argument("--outdir", default=str(ROOT / "results/temporal/scale_multiplex/D3b_analysis"))
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    aroot = Path(args.d3a_dir)
    broot = Path(args.d3b_dir)
    out = Path(args.outdir) / (args.name or time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)

    lines = ["D3b delayed-cosine vs D3a constant-lr (same seed, same objective)",
             "onset rule: first of two consecutive D3a checkpoints with far c03 >= 0.75",
             ""]
    csv_rows = []
    all_prefix_ok = True
    all_post_changed = True
    for label, base_label in PAIRS.items():
        base_dir = aroot / base_label
        new_dir = broot / label
        if not (base_dir / "effect.csv").exists():
            lines.append("[%s] MISSING baseline %s" % (label, base_dir)); all_prefix_ok = False; continue
        if not (new_dir / "effect.csv").exists():
            lines.append("[%s] MISSING delayed run %s" % (label, new_dir)); all_prefix_ok = False; continue

        base_rows = all_rows(base_dir)
        new_rows = all_rows(new_dir)
        start = onset_from_baseline(base_rows)
        ok, msg = prefix_check(base_rows, new_rows, start)
        all_prefix_ok = all_prefix_ok and ok
        md = max_abs_delta_after(base_rows, new_rows, start)
        post_changed = md > 0
        all_post_changed = all_post_changed and post_changed
        b = analyze(base_dir)
        n = analyze(new_dir)

        lines += [
            "=" * 72,
            "[%s] vs [%s]   lr_decay_start=r%s" % (label, base_label, start),
            "  prefix through r%s: %s -- %s" % (start, "PASS" if ok else "FAIL", msg),
            "  max |effect delta| after onset: %.6g" % md,
            "  post-onset change: " + ("YES" if post_changed else "NO (!! check LR schedule)"),
            "  baseline: selected r%d feasible=%s verdict=%s" % (b["rnd"], b["feasible"], b["ver"]),
            "    far  " + fmt_band(b["sel"]["all"]["far"]),
            "    mid  " + fmt_band(b["sel"]["all"]["mid"]),
            "    near " + fmt_band(b["sel"]["all"]["near"]),
            "    stability 200-300: " + str(b["st"]),
            "  delayed : selected r%d feasible=%s verdict=%s" % (n["rnd"], n["feasible"], n["ver"]),
            "    far  " + fmt_band(n["sel"]["all"]["far"]),
            "    mid  " + fmt_band(n["sel"]["all"]["mid"]),
            "    near " + fmt_band(n["sel"]["all"]["near"]),
            "    stability 200-300: " + str(n["st"]),
            "  delta (delayed - baseline): "
            "far_c03=%+.3f far_min=%+.3f far_mean=%+.3f mid_c03=%+.3f mid_mean=%+.3f" % (
                n["sel"]["all"]["far"]["c03"] - b["sel"]["all"]["far"]["c03"],
                n["sel"]["all"]["far"]["mn"] - b["sel"]["all"]["far"]["mn"],
                n["sel"]["all"]["far"]["mean"] - b["sel"]["all"]["far"]["mean"],
                n["sel"]["all"]["mid"]["c03"] - b["sel"]["all"]["mid"]["c03"],
                n["sel"]["all"]["mid"]["mean"] - b["sel"]["all"]["mid"]["mean"],
            ),
            "  far_range: %.3f -> %.3f   mid_range: %.3f -> %.3f" % (
                b["st"].get("far_range", 0), n["st"].get("far_range", 0),
                b["st"].get("mid_range", 0), n["st"].get("mid_range", 0)),
            "",
        ]
        for tag, rr, res in (("baseline", base_label, b), ("delayed", label, n)):
            sel = res["sel"]
            csv_rows.append(dict(
                pair=label, role=tag, run=rr, lr_decay_start=start,
                prefix_ok=ok, selected_round=res["rnd"], feasible=res["feasible"],
                verdict=res["ver"], far_c03=sel["all"]["far"]["c03"],
                far_min=sel["all"]["far"]["mn"], far_mean=sel["all"]["far"]["mean"],
                mid_c03=sel["all"]["mid"]["c03"], mid_mean=sel["all"]["mid"]["mean"],
                near_c03=sel["all"]["near"]["c03"],
                far_range_200_300=res["st"].get("far_range", ""),
                mid_range_200_300=res["st"].get("mid_range", ""),
            ))

    lines.append("PREFIX GATE: " + ("PASS" if all_prefix_ok else "FAIL"))
    lines.append("POST-ONSET CHANGE: " + ("YES" if all_post_changed else "NO (!! check LR schedule)"))
    (out / "check.txt").write_text("\n".join(lines) + "\n")
    if csv_rows:
        with open(out / "comparison.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader(); w.writerows(csv_rows)
    print("\n".join(lines))
    print("==> wrote", out)
    return 0 if all_prefix_ok else 1


if __name__ == "__main__":
    sys.exit(main())
