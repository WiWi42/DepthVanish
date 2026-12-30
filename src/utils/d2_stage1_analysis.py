# -*- encoding: utf-8 -*-
"""Pure-NumPy summarisation and screening logic for D2 Stage 1 forward probes.

Kept separate from the GPU runner so the pre-registered aggregation and screening rules
(far guard, strict far-clean check, mid-effective gain, random-control specificity) can be
unit-tested locally without torch or the victim.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Sequence

import numpy as np

# Frame windows and split fixed by the project protocol.
FAR_WIN = (270, 285)
MID_WIN = (286, 300)
NEAR_WIN = (301, 306)
HOLDOUT_FRAMES = (277, 278, 279, 280, 291, 292, 293, 294)
FAILING_MID_TRAIN = (297, 298, 300)
COVERAGE_THRESHOLD = 0.3
FAR_GUARD = dict(c03=0.90, mean=0.410, min=0.273)

# Minimum effect sizes frozen in docs/scale_multiplex/d2/stage1/03b_step0_probe_a_settings.md.
MIN_MID_MEAN_GAIN = 0.02
MIN_FAILING_FRAME_GAIN = 0.10
MAX_OVERALL_MEAN_DROP = 0.005
# Probe B-amend far-preservation criteria (pre-registered in 03e): the far mean may not drop by
# more than the overall-mean tolerance, and the candidate may consume at most half of the base's
# margin between its far minimum and the far-guard floor.
FAR_MEAN_TOL = 0.005
FAR_MIN_MARGIN_FRACTION = 0.5


def band_of_frame(frame: int) -> str:
    f = int(frame)
    if FAR_WIN[0] <= f <= FAR_WIN[1]:
        return "far"
    if MID_WIN[0] <= f <= MID_WIN[1]:
        return "mid"
    if NEAR_WIN[0] <= f <= NEAR_WIN[1]:
        return "near"
    return "other"


def split_of_frame(frame: int) -> str:
    return "holdout" if int(frame) in HOLDOUT_FRAMES else "train"


def _stats(vals: Iterable[float]) -> Dict[str, float]:
    a = np.asarray(list(vals), dtype=np.float64)
    if a.size == 0:
        return dict(n=0, c03=float("nan"), mean=float("nan"), median=float("nan"),
                    std=float("nan"), min=float("nan"), max=float("nan"))
    return dict(
        n=int(a.size),
        c03=float((a >= COVERAGE_THRESHOLD).mean()),
        mean=float(a.mean()),
        median=float(np.median(a)),
        std=float(a.std()),
        min=float(a.min()),
        max=float(a.max()),
    )


def build_summary(per_frame: Sequence[dict]) -> List[dict]:
    """Condition x split x band summary rows."""
    by_cond = defaultdict(list)
    for r in per_frame:
        by_cond[r["condition"]].append(r)
    out = []
    for cond, rows in by_cond.items():
        for split in ("train", "holdout", "all"):
            srows = rows if split == "all" else [r for r in rows if r["split"] == split]
            for band in ("overall", "far", "mid", "near"):
                brows = srows if band == "overall" else [r for r in srows if r["band"] == band]
                if not brows:
                    continue
                st = _stats([r["suppression"] for r in brows])
                out.append(dict(condition=cond, split=split, band=band, **st))
    out.sort(key=lambda r: (
        r["condition"],
        ("train", "holdout", "all").index(r["split"]),
        ("overall", "far", "mid", "near").index(r["band"]),
    ))
    return out


def build_seed_summary(per_frame: Sequence[dict], seeds: Sequence[int]) -> List[dict]:
    """Per-seed condition x split x band summary from ``suppression_s<k>`` columns."""
    by_cond = defaultdict(list)
    for r in per_frame:
        by_cond[r["condition"]].append(r)
    out = []
    for cond, rows in by_cond.items():
        for seed in seeds:
            key = f"suppression_s{int(seed)}"
            for split in ("train", "holdout", "all"):
                srows = rows if split == "all" else [r for r in rows if r["split"] == split]
                for band in ("overall", "far", "mid", "near"):
                    brows = srows if band == "overall" else [r for r in srows if r["band"] == band]
                    if not brows:
                        continue
                    st = _stats([r[key] for r in brows])
                    out.append(dict(condition=cond, seed=int(seed), split=split, band=band, **st))
    out.sort(key=lambda r: (
        r["condition"], int(r["seed"]),
        ("train", "holdout", "all").index(r["split"]),
        ("overall", "far", "mid", "near").index(r["band"]),
    ))
    return out


def summary_for_seed(seed_summary: Sequence[dict], seed: int = 0) -> List[dict]:
    """Strip the seed field for one seed, yielding the same shape as build_summary()."""
    return [{k: v for k, v in r.items() if k != "seed"}
            for r in seed_summary if int(r["seed"]) == int(seed)]


def build_condition_summaries(per_frame: Sequence[dict],
                              summary_rows: Sequence[dict]) -> List[dict]:
    """One screening record per condition, relative to the same-run B0_zero baseline.

    Screening definitions (frozen in 03b_step0_probe_a_settings.md):
      far_clean     = training far guard passes AND no training far coverage loss vs B0;
      mid_gain_ok   = training mid mean gain >= .02 AND at least one failing training
                      mid frame (297/298/300) improves by >= .10;
      overall_ok    = training overall coverage does not fall below B0 AND overall mean
                      does not fall by more than .005;
      positive_raw  = far_clean AND mid_gain_ok AND overall_ok.
    Probe B-amend additionally computes far_mean_delta, far_min_delta, far_margin_floor,
    far_preserved (a continuous far-margin criterion), mid_mean_ok and far_preserved_window;
    these do not change positive_raw or the earlier flags.
    This is only a screen helper for reading the batch; Stage 1 conclusions still require
    the random-control specificity and the protocol's attribution logic.
    """
    idx = {(r["condition"], r["split"], r["band"]): r for r in summary_rows}
    supp = {(r["condition"], int(r["frame"])): float(r["suppression"]) for r in per_frame}
    labels = sorted({r["condition"] for r in per_frame})
    assert "B0_zero" in labels, "every Stage 1 batch must contain a same-run B0_zero reference"

    def m(cond, split, band, key):
        return float(idx.get((cond, split, band), {}).get(key, float("nan")))

    b0 = dict(
        train_overall_c03=m("B0_zero", "train", "overall", "c03"),
        train_overall_mean=m("B0_zero", "train", "overall", "mean"),
        train_mid_mean=m("B0_zero", "train", "mid", "mean"),
        train_far_c03=m("B0_zero", "train", "far", "c03"),
        train_far_mean=m("B0_zero", "train", "far", "mean"),
        train_far_min=m("B0_zero", "train", "far", "min"),
    )
    out = []
    for cond in labels:
        train_far = idx.get((cond, "train", "far"), {})
        train_mid = idx.get((cond, "train", "mid"), {})
        train_overall = idx.get((cond, "train", "overall"), {})
        all_overall = idx.get((cond, "all", "overall"), {})
        holdout_overall = idx.get((cond, "holdout", "overall"), {})
        train_near = idx.get((cond, "train", "near"), {})

        far_c03 = float(train_far.get("c03", float("nan")))
        far_mean = float(train_far.get("mean", float("nan")))
        far_min = float(train_far.get("min", float("nan")))
        far_guard_pass = bool(
            np.isfinite(far_c03) and np.isfinite(far_mean) and np.isfinite(far_min)
            and far_c03 >= FAR_GUARD["c03"] - 1e-12
            and far_mean >= FAR_GUARD["mean"] - 1e-12
            and far_min >= FAR_GUARD["min"] - 1e-12
        )
        far_clean = bool(far_guard_pass and far_c03 >= b0["train_far_c03"] - 1e-12)

        mid_mean_gain = float(train_mid.get("mean", float("nan")) - b0["train_mid_mean"])
        gains = {
            f: supp[(cond, f)] - supp[("B0_zero", f)]
            for f in FAILING_MID_TRAIN
            if (cond, f) in supp and ("B0_zero", f) in supp
        }
        max_failing_gain = float(max(gains.values())) if gains else float("nan")
        n_failing_improved_010 = int(sum(1 for v in gains.values() if v >= MIN_FAILING_FRAME_GAIN - 1e-12))
        mid_gain_ok = bool(
            np.isfinite(mid_mean_gain) and np.isfinite(max_failing_gain)
            and mid_mean_gain >= MIN_MID_MEAN_GAIN - 1e-12
            and max_failing_gain >= MIN_FAILING_FRAME_GAIN - 1e-12
        )
        overall_ok = bool(
            np.isfinite(train_overall.get("c03", float("nan")))
            and np.isfinite(train_overall.get("mean", float("nan")))
            and float(train_overall["c03"]) >= b0["train_overall_c03"] - 1e-12
            and float(train_overall["mean"]) >= b0["train_overall_mean"] - MAX_OVERALL_MEAN_DROP - 1e-12
        )
        positive_raw = bool(far_clean and mid_gain_ok and overall_ok)
        far_mean_delta = float(far_mean - b0["train_far_mean"])
        far_min_delta = float(far_min - b0["train_far_min"])
        far_margin_floor = float(
            FAR_GUARD["min"]
            + FAR_MIN_MARGIN_FRACTION * (b0["train_far_min"] - FAR_GUARD["min"])
        )
        far_preserved = bool(
            far_guard_pass
            and far_c03 >= b0["train_far_c03"] - 1e-12
            and far_mean_delta >= -FAR_MEAN_TOL - 1e-12
            and far_min >= far_margin_floor - 1e-12
        )
        mid_mean_ok = bool(mid_mean_gain >= MIN_MID_MEAN_GAIN - 1e-12)
        far_preserved_window = bool(far_preserved and mid_mean_ok and overall_ok)
        out.append(dict(
            condition=cond,
            train_overall_c03=float(train_overall.get("c03", float("nan"))),
            train_overall_mean=float(train_overall.get("mean", float("nan"))),
            train_far_c03=far_c03,
            train_far_mean=far_mean,
            train_far_min=far_min,
            train_mid_c03=float(train_mid.get("c03", float("nan"))),
            train_mid_mean=float(train_mid.get("mean", float("nan"))),
            train_mid_min=float(train_mid.get("min", float("nan"))),
            train_near_c03=float(train_near.get("c03", float("nan"))),
            all_overall_c03=float(all_overall.get("c03", float("nan"))),
            all_overall_mean=float(all_overall.get("mean", float("nan"))),
            holdout_overall_c03=float(holdout_overall.get("c03", float("nan"))),
            holdout_overall_mean=float(holdout_overall.get("mean", float("nan"))),
            far_guard_pass=int(far_guard_pass),
            far_clean=int(far_clean),
            mid_mean_gain=mid_mean_gain,
            max_failing_mid_gain=max_failing_gain,
            n_failing_improved_010=n_failing_improved_010,
            mid_gain_ok=int(mid_gain_ok),
            overall_ok=int(overall_ok),
            positive_raw=int(positive_raw),
            far_mean_delta=float(far_mean_delta),
            far_min_delta=float(far_min_delta),
            far_margin_floor=float(far_margin_floor),
            far_preserved=int(far_preserved),
            mid_mean_ok=int(mid_mean_ok),
            far_preserved_window=int(far_preserved_window),
            _gains=gains,
        ))
    return out


def add_specificity(condition_summaries: List[dict], cond_meta: Dict[str, dict]) -> None:
    """Attach random-control specificity to graft records (in place)."""
    by_label = {r["condition"]: r for r in condition_summaries}
    for rec in condition_summaries:
        label = rec["condition"]
        meta = cond_meta[label]
        rec["specific_positive"] = ""
        rec["specificity_note"] = ""
        if meta["group"] == "graft_g1g2":
            rand_label = f"{meta['source']}__random_g1g2_s{meta['scale']:.2f}"
            rand = by_label.get(rand_label)
            if rand is None:
                rec["specificity_note"] = f"missing random control {rand_label}"
            else:
                rec["specific_positive"] = int(bool(rec["positive_raw"]) and not bool(rand["positive_raw"]))
                rec["specificity_note"] = (
                    f"random control {rand_label}: positive_raw={rand['positive_raw']}"
                )
        elif meta["group"] == "graft_g1":
            rec["specific_positive"] = "pending"
            rec["specificity_note"] = (
                "G1-only random control not run in first batch; required before a G1-only positive claim"
            )
        elif meta["group"] == "graft_g2":
            rand_label = f"{meta['source']}__g2_random_s{meta['scale']:.2f}"
            rand = by_label.get(rand_label)
            if rand is None:
                rec["specificity_note"] = f"missing random control {rand_label}"
            else:
                rec["specific_positive"] = int(bool(rec["positive_raw"]) and not bool(rand["positive_raw"]))
                rec["specificity_note"] = (
                    f"random control {rand_label}: positive_raw={rand['positive_raw']}"
                )
        elif meta["group"] == "structured_g2":
            rec["specificity_note"] = (
                "structured G2 candidate pattern; compare against same-scale random controls and B0"
            )
        elif meta["group"] == "microtexture_g0":
            if meta.get("source") == "RANDOM":
                rec["specificity_note"] = (
                    "matched G0-grain random microtexture control; no source pairing"
                )
            else:
                rec["specificity_note"] = (
                    "G0-grain organization probe; compare with G0MICRO__random and the exact "
                    "Probe B CHECKER/HSTRIPE bridges; no formal paired specificity"
                )
        elif meta["group"] == "reference_g2":
            rec["specificity_note"] = (
                "Probe B reference board (same seeds); near-positive calibration, not a new organization"
            )
        elif meta["group"] == "probe_c_inherit":
            rec["specificity_note"] = (
                "inherited FULL1 G2 s=.50 carrier bridge; compare with FREE/FLAT/RANDOM controls "
                "and the FARCONS counterpart"
            )
        elif meta["group"] == "probe_c_free":
            rec["specificity_note"] = (
                "free/unconstrained full-detail control at matched post-clip pixel detail RMS; "
                "no parent-mean preservation"
            )
        elif meta["group"] == "probe_c_flat":
            rec["specificity_note"] = (
                "flat-coarse envelope control with the same inherited detail; tests whether "
                "the B0 coarse envelope interacts with the detail"
            )
        elif meta["group"] == "probe_c_random":
            rec["specificity_note"] = (
                "matched-amplitude random free-detail control; compare with FREE and INHERIT"
            )
        elif meta["group"] == "probe_c_stress":
            rec["specificity_note"] = (
                "HSTRIPE s=1.00 stress bridge; compare with the FARCONS counterpart"
            )
        elif meta["group"] == "probe_c_constraint":
            rec["specificity_note"] = (
                "actual-far sampling tolerance probe; compare with its inherited carrier "
                "and with the attribution controls"
            )
