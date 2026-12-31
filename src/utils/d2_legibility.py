# -*- encoding: utf-8 -*-
"""Frozen settings, arm profiles and decision rules for the D2 Route 1b legibility protocol.

Protocol: docs/scale_multiplex/d2/legibility_stage0_route1_protocol.md (v1)
Settings: docs/scale_multiplex/d2/legibility_route1b_settings.md

This module is torch-free so the launcher, report and local self-tests can validate the
pre-registered arm settings and selection rules without the victim model or a GPU.

Default packet: R1b (main), R1a (G1-only control), C0 (no-clarity control).
Naive scan: S1-S5 and S7-S10; S6 is skipped because Stage 0 found no far-safe clear G0
initialization (see docs/scale_multiplex/d2/legibility_stage0_result.md).
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import d2_oldlogic as O

# --------------------------------------------------------------------------- frozen constants
PROTOCOL = "legibility_route1b_v1"
DEFAULT_ROUNDS = O.DEFAULT_ROUNDS            # 60
DEFAULT_CHECKPOINT_INTERVAL = O.DEFAULT_CHECKPOINT_INTERVAL  # 10
DEFAULT_LR = O.DEFAULT_LR                    # 0.01
DEFAULT_TOTAL_CLARITY_SHARE = 0.04           # 4% of mid-data gradient norm at B0
FAR_HINGE_DELTA = O.FAR_HINGE_DELTA          # 0.005
FAR_HINGE_WEIGHT = O.FAR_HINGE_WEIGHT        # 1.0
PROBE_STD = 0.01
PROBE_SEED = 0

TRAIN_MID_FRAMES = O.TRAIN_MID_FRAMES
TRAIN_FAR_FRAMES = O.TRAIN_FAR_FRAMES
HOLDOUT_FRAMES = O.HOLDOUT_FRAMES
FAILING_MID_TRAIN = O.FAILING_MID_TRAIN
N_TRAIN_MID = O.N_TRAIN_MID
MIN_MID_MEAN_GAIN = O.MIN_MID_MEAN_GAIN
MIN_FAILING_FRAME_GAIN = O.MIN_FAILING_FRAME_GAIN
FAR_MEAN_TOL = O.FAR_MEAN_TOL
FAR_MIN_MARGIN_FRACTION = O.MIN_FAR_MARGIN_FRACTION
FAR_GUARD_MIN = O.FAR_GUARD_MIN
COVERAGE_THRESHOLD = O.COVERAGE_THRESHOLD

# Clarity terms.  ``tv0``/``ent0`` live on G0 (8x9); ``tv1``/``energy1`` on the G1/B1 state.
CLARITY_TERMS: Tuple[str, ...] = ("tv0", "ent0", "tv1", "energy1")
CLARITY_TERM_LABELS = {
    "tv0": "G0 TV",
    "ent0": "G0 entropy",
    "tv1": "B1/G1 TV",
    "energy1": "G1 energy",
}

CONTROL_ORDER: Tuple[str, ...] = ("B0_zero", "H_r040", "H_r060", "P_r060")
DEFAULT_ARMS: Tuple[str, ...] = ("R1b", "R1a", "C0")
SCAN_ARMS: Tuple[str, ...] = ("S1", "S2", "S3", "S4", "S5", "S7", "S8", "S9", "S10")
SKIPPED_ARMS: Tuple[str, ...] = ("S6",)
ALL_ARMS: Tuple[str, ...] = DEFAULT_ARMS + SCAN_ARMS + SKIPPED_ARMS

DEFAULT_OUT_ROOT = "results/temporal/scale_multiplex/D2/legibility_route1b"


def _shares(tv0: float, ent0: float, tv1: float, energy1: float) -> Dict[str, float]:
    return {"tv0": float(tv0), "ent0": float(ent0), "tv1": float(tv1), "energy1": float(energy1)}


# --------------------------------------------------------------------------- arm profiles
# Every arm uses B0 init, mid-only data, far hinge (delta .005, weight 1.0), no near/G2/EOT.
# ``shares`` are fractions of the nominal clarity-gradient budget ``clarity_total`` at B0.
# A zero share removes that term; the effective budget is total * sum(shares).
_ARM_PROFILES: Dict[str, dict] = {
    "R1b": dict(
        group="default", role="main", stage="g0g1", rounds=60, lr=0.01,
        clarity_total=0.04, shares=_shares(0.60, 0.05, 0.35, 0.0),
        factor="default Route 1b", purpose="trainable G0+G1 with G0/B1 clarity and far hinge",
        notes="Default primary packet. G0 and G1 co-adapt from B0 under a 4% clarity-gradient budget.",
    ),
    "R1a": dict(
        group="default", role="control_g1_only", stage="g1", rounds=60, lr=0.01,
        clarity_total=0.04, shares=_shares(0.0, 0.0, 0.35, 0.0),
        factor="G0 frozen at B0; clarity on G1/B1 only",
        purpose="isolate G1 clarity while keeping B0's G0 layout",
        notes="Uses only the default B1 TV component: 35% of the 4% budget = 1.4% of the mid-data "
              "gradient norm at B0. G0 TV/entropy are absent because G0 is frozen, not silently "
              "renormalized to 4%.",
    ),
    "C0": dict(
        group="default", role="control_no_clarity", stage="g0g1", rounds=60, lr=0.01,
        clarity_total=0.0, shares=_shares(0.0, 0.0, 0.0, 0.0),
        factor="clarity loss off", purpose="same G0+G1 capacity as R1b without clarity",
        notes="No clarity gradient; isolates the attack cost of the clarity loss at matched capacity.",
    ),
    "S1": dict(
        group="scan", role="scan", stage="g0g1", rounds=60, lr=0.01,
        clarity_total=0.02, shares=_shares(0.60, 0.05, 0.35, 0.0),
        factor="lower clarity strength", purpose="test total clarity budget 2% instead of 4%",
        notes="Split unchanged 60/5/35; effective clarity budget 2% of mid-data gradient at B0.",
    ),
    "S2": dict(
        group="scan", role="scan", stage="g0g1", rounds=60, lr=0.01,
        clarity_total=0.08, shares=_shares(0.60, 0.05, 0.35, 0.0),
        factor="higher clarity strength", purpose="test total clarity budget 8% instead of 4%",
        notes="Split unchanged 60/5/35; effective clarity budget 8% of mid-data gradient at B0.",
    ),
    "S3": dict(
        group="scan", role="scan", stage="g0g1", rounds=60, lr=0.01,
        clarity_total=0.04, shares=_shares(0.65, 0.0, 0.35, 0.0),
        factor="entropy off", purpose="test TV-only clarity (G0 TV 65% + B1 TV 35%)",
        notes="G0 entropy removed; TV shares rebalanced to keep the 4% budget.",
    ),
    "S4": dict(
        group="scan", role="scan", stage="g0g1", rounds=60, lr=0.01,
        clarity_total=0.04, shares=_shares(0.50, 0.15, 0.35, 0.0),
        factor="more entropy", purpose="test stronger G0 entropy (15%) at the same 4% budget",
        notes="G0 TV reduced to 50%, G0 entropy raised to 15%; B1 TV stays 35%.",
    ),
    "S5": dict(
        group="scan", role="scan", stage="g0g1", rounds=60, lr=0.01,
        clarity_total=0.04, shares=_shares(0.60, 0.05, 0.0, 0.0),
        factor="G1 clarity off", purpose="test G0-only clarity (G0 TV + G0 entropy)",
        notes="B1 TV removed; actual clarity budget = 65% of 4% = 2.6% of mid-data gradient at B0.",
    ),
    "S6": dict(
        group="scan", role="scan", stage="g0g1", rounds=60, lr=0.01,
        clarity_total=0.04, shares=_shares(0.60, 0.05, 0.35, 0.0),
        factor="clear G0 initialization", purpose="initialize G0 from a Stage 0 clear B0-G0-K* board",
        notes="SKIPPED: Stage 0 found no visually clear and far-safe B0-G0-K* initialization.",
        skipped=True, skip_reason="Stage 0: all K-tone transforms failed far; no far-safe clear G0 init.",
    ),
    "S7": dict(
        group="scan", role="scan", stage="g0g1", rounds=120, lr=0.01,
        clarity_total=0.04, shares=_shares(0.60, 0.05, 0.35, 0.0),
        factor="longer training", purpose="test 120 rounds at lr 0.01 with default clarity",
        notes="Default loss and lr; checkpoints every 10 up to r120.",
    ),
    "S8": dict(
        group="scan", role="scan", stage="g0g1", rounds=60, lr=0.005,
        clarity_total=0.04, shares=_shares(0.60, 0.05, 0.35, 0.0),
        factor="lower learning rate", purpose="test lr 0.005 for 60 rounds with default clarity",
        notes="Default loss; optimizer Adam lr 0.005.",
    ),
    "S9": dict(
        group="scan", role="scan", stage="g0g1", rounds=60, lr=0.02,
        clarity_total=0.04, shares=_shares(0.60, 0.05, 0.35, 0.0),
        factor="higher learning rate", purpose="test lr 0.02 for 60 rounds with default clarity",
        notes="Default loss; optimizer Adam lr 0.02.",
    ),
    "S10": dict(
        group="scan", role="scan", stage="g0g1", rounds=60, lr=0.01,
        clarity_total=0.04, shares=_shares(0.55, 0.05, 0.25, 0.15),
        factor="G1 energy on", purpose="test G1 energy penalty with G0 TV/entropy and B1 TV",
        notes="G1 energy share 15%; calibrated at the deterministic G1 probe (std .01).",
    ),
}

# Fill derived fields and fail loudly on any malformed profile.
ARM_PROFILES: Dict[str, dict] = {}
for _name, _p in _ARM_PROFILES.items():
    prof = dict(_p)
    prof["arm"] = _name
    prof["label"] = f"Arm {_name}"
    shares = {t: float(prof["shares"][t]) for t in CLARITY_TERMS}
    prof["shares"] = shares
    active = tuple(t for t in CLARITY_TERMS if shares[t] > 1e-15)
    active_share = float(sum(shares[t] for t in active))
    total = float(prof["clarity_total"])
    prof["active_terms"] = active
    prof["active_share"] = active_share
    prof["effective_clarity_share"] = float(total * active_share)
    prof["effective_clarity_pct"] = 100.0 * total * active_share
    prof["clarity_off"] = bool(total == 0.0 and active_share == 0.0)
    prof["skipped"] = bool(prof.get("skipped", False))
    prof["stage"] = str(prof["stage"])
    prof["rounds"] = int(prof["rounds"])
    prof["lr"] = float(prof["lr"])
    _ckpt = int(prof.get("checkpoint_interval", DEFAULT_CHECKPOINT_INTERVAL))
    prof["checkpoints"] = tuple(range(_ckpt, prof["rounds"] + 1, _ckpt))
    if prof["stage"] not in ("g1", "g0g1"):
        raise ValueError(f"{_name}: stage must be g1 or g0g1, got {prof['stage']!r}")
    if total < 0.0:
        raise ValueError(f"{_name}: negative clarity_total")
    if any(v < 0.0 for v in shares.values()):
        raise ValueError(f"{_name}: negative clarity share")
    if sum(shares.values()) > 1.0 + 1e-12:
        raise ValueError(f"{_name}: clarity shares sum to {sum(shares.values()):.6f} > 1")
    if total > 0.0 and not active:
        raise ValueError(f"{_name}: positive clarity_total with no active term")
    if prof["clarity_off"] and any(v != 0.0 for v in shares.values()):
        raise ValueError(f"{_name}: clarity off but non-zero shares")
    if prof["stage"] == "g1":
        if shares["tv0"] != 0.0 or shares["ent0"] != 0.0 or shares["energy1"] != 0.0:
            raise ValueError(f"{_name}: g1 (frozen-G0) arm may only use tv1 clarity")
    ARM_PROFILES[_name] = prof


def get_profile(arm: str) -> dict:
    if arm not in ARM_PROFILES:
        raise KeyError(f"unknown legibility arm {arm!r}; known: {sorted(ARM_PROFILES)}")
    return ARM_PROFILES[arm]


def expected_config(arm: str) -> Dict[str, object]:
    """Exact config key/value pairs the trainer validates for a pre-registered arm."""
    p = get_profile(arm)
    return {
        "exp.d2_legibility": 1,
        "exp.d2_arm": arm,
        "exp.d2_stage": p["stage"],
        "exp.round": p["rounds"],
        "optimizer.lr": p["lr"],
        "exp.n_checkpoint": DEFAULT_CHECKPOINT_INTERVAL,
        "exp.d2_clarity_total": p["clarity_total"],
        "exp.d2_clarity_share_tv0": p["shares"]["tv0"],
        "exp.d2_clarity_share_ent0": p["shares"]["ent0"],
        "exp.d2_clarity_share_tv1": p["shares"]["tv1"],
        "exp.d2_clarity_share_energy1": p["shares"]["energy1"],
        "exp.d2_far_hinge": 1,
        "exp.d2_far_hinge_delta": FAR_HINGE_DELTA,
    }


def validate_effective_settings(arm: str, *, stage: str, rounds: int, lr: float,
                                clarity_total: float, shares: Mapping[str, float],
                                n_checkpoint: int, far_hinge: int,
                                far_hinge_delta: float, smoke: bool = False) -> dict:
    """Validate an arm's effective trainer settings against the frozen profile.

    Returns the profile; raises ValueError on any mismatch.  This prevents a run labelled
    R1b/S3/... from silently using different clarity shares, stage, schedule or hinge.
    ``smoke=True`` is the explicit 2-round/checkpoint-1 plumbing test of R1b only; it
    keeps the R1b stage/clarity/hinge settings and is never accepted by the report.
    """
    p = get_profile(arm)
    errs: List[str] = []
    if smoke and arm != "R1b":
        errs.append(f"smoke mode is defined for R1b only, got {arm}")
    exp_rounds = 2 if smoke else p["rounds"]
    exp_ckpt = 1 if smoke else DEFAULT_CHECKPOINT_INTERVAL
    if p["skipped"]:
        errs.append(f"arm {arm} is recorded as skipped: {p.get('skip_reason', '')}")
    if str(stage) != p["stage"]:
        errs.append(f"stage={stage!r}, expected {p['stage']!r}")
    if int(rounds) != exp_rounds:
        errs.append(f"round={rounds}, expected {exp_rounds}")
    if abs(float(lr) - p["lr"]) > 1e-12:
        errs.append(f"lr={lr}, expected {p['lr']}")
    if int(n_checkpoint) != exp_ckpt:
        errs.append(f"n_checkpoint={n_checkpoint}, expected {exp_ckpt}")
    if int(far_hinge) != 1:
        errs.append(f"d2_far_hinge={far_hinge}, expected 1")
    if abs(float(far_hinge_delta) - FAR_HINGE_DELTA) > 1e-12:
        errs.append(f"far_hinge_delta={far_hinge_delta}, expected {FAR_HINGE_DELTA}")
    if abs(float(clarity_total) - p["clarity_total"]) > 1e-12:
        errs.append(f"clarity_total={clarity_total}, expected {p['clarity_total']}")
    for t in CLARITY_TERMS:
        got = float(shares.get(t, float("nan")))
        want = p["shares"][t]
        if not math.isfinite(got) or abs(got - want) > 1e-12:
            errs.append(f"clarity share {t}={got}, expected {want}")
    if errs:
        raise ValueError(f"legibility arm {arm} settings mismatch: " + "; ".join(errs))
    return p


def arms_for_mode(mode: str) -> Tuple[str, ...]:
    """Arms included in a report mode: default, scan, all, or an explicit comma list."""
    m = str(mode).strip().lower()
    if m == "default":
        return DEFAULT_ARMS
    if m == "scan":
        return ("R1b",) + SCAN_ARMS
    if m == "all":
        return DEFAULT_ARMS + SCAN_ARMS
    if m in ("controls", "none"):
        return ()
    names = tuple(x.strip() for x in str(mode).split(",") if x.strip())
    bad = [x for x in names if x not in ARM_PROFILES or ARM_PROFILES[x]["skipped"]]
    if bad:
        raise ValueError(f"invalid/skipped report arms: {bad}")
    return names


def condition_labels(arms: Iterable[str]) -> List[str]:
    out: List[str] = []
    for arm in arms:
        p = get_profile(arm)
        if p["skipped"]:
            continue
        for r in p["checkpoints"]:
            out.append(f"{arm}_r{int(r):03d}")
    return out


def expected_condition_order(arms: Iterable[str]) -> List[str]:
    return list(CONTROL_ORDER) + condition_labels(arms)


# --------------------------------------------------------------------------- selection / verdicts
def _flag(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y")
    return bool(value)


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def feasible_record(rec: Mapping) -> bool:
    """Attack feasibility frozen in v1: far_preserved AND overall_ok."""
    return bool(_flag(rec.get("far_preserved")) and _flag(rec.get("overall_ok")))


def normalize_visual(value) -> Optional[bool]:
    """Map a visual-review JSON/CLI value to True/False/None (pending)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    s = str(value).strip().lower()
    if s in ("true", "1", "yes", "accept", "accepted", "pass", "passed"):
        return True
    if s in ("false", "0", "no", "reject", "rejected", "fail", "failed"):
        return False
    return None


def visual_status(condition: str, visual_map: Optional[Mapping]) -> str:
    if not visual_map or condition not in visual_map:
        return "pending"
    v = normalize_visual(visual_map.get(condition))
    if v is True:
        return "accepted"
    if v is False:
        return "rejected"
    return "pending"


def select_attack_primary(records: Sequence[Mapping]) -> Optional[Mapping]:
    """Best feasible checkpoint for attack only (old-logic rule; clarity not applied)."""
    feasible = [r for r in records if feasible_record(r)]
    if not feasible:
        return None
    return max(feasible, key=lambda r: (
        float(r.get("train_mid_mean", float("-inf"))),
        float(r.get("train_mid_c03", float("-inf"))),
        int(r.get("round", -1)),
    ))


def select_legibility_primary(records: Sequence[Mapping],
                              visual_map: Optional[Mapping]) -> Optional[Mapping]:
    """Best feasible + visually accepted checkpoint (protocol §4.5).

    Ties on training-mid mean break on the later round.  Holdout never participates.
    """
    chosen = []
    for r in records:
        if not feasible_record(r):
            continue
        if visual_status(str(r.get("condition")), visual_map) != "accepted":
            continue
        chosen.append(r)
    if not chosen:
        return None
    return max(chosen, key=lambda r: (
        float(r.get("train_mid_mean", float("-inf"))),
        int(r.get("round", -1)),
    ))


def classify_condition(rec: Mapping, b0: Mapping, visual_map: Optional[Mapping] = None) -> dict:
    """Per-condition attack + clarity-gate flags relative to B0."""
    cls = O.classify_selected(dict(rec), dict(b0))
    status = visual_status(str(rec.get("condition")), visual_map)
    feas = feasible_record(rec)
    legibility_ok = bool(feas and status == "accepted")
    positive = bool(legibility_ok and cls["positive"])
    partial = bool(legibility_ok and cls["partial"])
    if positive:
        verdict = "legibility positive: " + cls["verdict"]
    elif partial:
        verdict = "legibility partial: " + cls["verdict"]
    elif legibility_ok:
        verdict = "legibility negative: feasible but mid mean gain < .02"
    elif feas and status == "pending":
        verdict = "pending visual review (attack-feasible)"
    elif feas and status == "rejected":
        verdict = "negative for legibility: visually rejected"
    elif status == "accepted" and not feas:
        verdict = "clarity accepted but attack-infeasible"
    else:
        verdict = cls["verdict"]
    out = dict(cls)
    out.update(
        visual_status=status,
        visual_accepted=int(status == "accepted"),
        visual_rejected=int(status == "rejected"),
        clear_legibility_pass=int(status == "accepted"),
        legibility_feasible=int(legibility_ok),
        legibility_positive=int(positive),
        legibility_partial=int(partial),
        legibility_verdict=verdict,
    )
    return out


def classify_arm(arm: str, records: Sequence[Mapping], b0: Mapping,
                 visual_map: Optional[Mapping] = None) -> dict:
    """Summarise one arm: attack-only primary, visual gate and legibility verdict."""
    p = get_profile(arm)
    recs = [r for r in records if r.get("arm") == arm]
    attack_primary = select_attack_primary(recs)
    attack_cls = O.classify_selected(attack_primary, dict(b0))

    feasible = [r for r in recs if feasible_record(r)]
    pending = [r for r in feasible if visual_status(str(r["condition"]), visual_map) == "pending"]
    rejected = [r for r in feasible if visual_status(str(r["condition"]), visual_map) == "rejected"]
    accepted = [r for r in feasible if visual_status(str(r["condition"]), visual_map) == "accepted"]

    selected = select_legibility_primary(recs, visual_map)
    selected_cls = O.classify_selected(selected, dict(b0)) if selected is not None else None

    positive = bool(selected is not None and selected_cls is not None and selected_cls["positive"])
    partial = bool(selected is not None and selected_cls is not None and selected_cls["partial"])
    if selected is not None:
        state = "positive" if positive else ("partial" if partial else "negative_mid")
        verdict = ("positive legibility result: " + selected_cls["verdict"]
                   if positive else
                   ("partial legibility result: " + selected_cls["verdict"] if partial else
                    "legibility negative: selected checkpoint is feasible + visually accepted "
                    "but mid mean gain < .02"))
    elif not feasible:
        state = "negative_no_feasible"
        verdict = "legibility negative: no far-preserved/overall-ok checkpoint"
    elif pending:
        state = "pending_visual"
        verdict = ("pending visual review: "
                   + ", ".join(str(r["condition"]) for r in pending)
                   + " are attack-feasible; apply user visual review to choose among them")
    elif rejected and not accepted:
        state = "negative_no_visual_pass"
        verdict = "legibility negative: all attack-feasible checkpoints were visually rejected"
    else:  # pragma: no cover - defensive
        state = "negative"
        verdict = "legibility negative"

    out = dict(
        arm=arm,
        group=p["group"],
        role=p["role"],
        stage=p["stage"],
        rounds=p["rounds"],
        lr=p["lr"],
        clarity_total=p["clarity_total"],
        clarity_shares=p["shares"],
        active_terms=list(p["active_terms"]),
        active_share=p["active_share"],
        effective_clarity_share=p["effective_clarity_share"],
        clarity_off=p["clarity_off"],
        attack_primary_round=(int(attack_primary["round"]) if attack_primary is not None else None),
        attack_primary_condition=(str(attack_primary["condition"]) if attack_primary is not None else ""),
        attack_primary_positive=int(attack_cls["positive"]),
        attack_primary_partial=int(attack_cls["partial"]),
        attack_primary_mid_mean_gain=float(attack_cls["mid_mean_gain"]),
        attack_primary_mid_c03_gain_frames=int(attack_cls["mid_c03_gain_frames"]),
        attack_primary_max_failing_gain=float(attack_cls["max_failing_mid_gain"]),
        selected_round=(int(selected["round"]) if selected is not None else None),
        selected_condition=(str(selected["condition"]) if selected is not None else ""),
        selected_mid_mean_gain=(float(selected_cls["mid_mean_gain"]) if selected_cls else float("nan")),
        selected_mid_c03_gain_frames=(int(selected_cls["mid_c03_gain_frames"]) if selected_cls else 0),
        selected_max_failing_gain=(float(selected_cls["max_failing_mid_gain"]) if selected_cls else float("nan")),
        feasible_checkpoints=[str(r["condition"]) for r in feasible],
        pending_visual_checkpoints=[str(r["condition"]) for r in pending],
        rejected_visual_checkpoints=[str(r["condition"]) for r in rejected],
        accepted_visual_checkpoints=[str(r["condition"]) for r in accepted],
        visual_review_required=True,
        legibility_state=state,
        positive=int(positive),
        partial=int(partial),
        verdict=verdict,
    )
    return out


def visual_review_template(conditions: Sequence[str]) -> Dict[str, Optional[bool]]:
    """JSON template for the user's primary visual clarity gate (null = pending)."""
    return {str(c): None for c in conditions}


def load_visual_review(path, *, conditions: Optional[Sequence[str]] = None) -> Dict[str, Optional[bool]]:
    """Load user visual review JSON; accepts a flat map or {'conditions': {...}}."""
    import json
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("conditions"), dict):
        data = data["conditions"]
    if not isinstance(data, dict):
        raise ValueError(f"visual review must be a JSON object: {p}")
    out: Dict[str, Optional[bool]] = {}
    for k, v in data.items():
        out[str(k)] = normalize_visual(v)
    if conditions is not None:
        unknown = sorted(set(out) - set(map(str, conditions)))
        if unknown:
            raise ValueError(f"visual review has unknown conditions: {unknown}")
    return out


def settings_rows(arms: Optional[Iterable[str]] = None) -> List[dict]:
    """Flat table of every arm's frozen settings, including skipped S6."""
    names = tuple(arms) if arms is not None else ALL_ARMS
    rows = []
    for arm in names:
        p = get_profile(arm)
        row = dict(
            arm=arm,
            group=p["group"],
            role=p["role"],
            stage=p["stage"],
            trainable_G0=("yes" if p["stage"] == "g0g1" else "no (B0 frozen)"),
            clarity_total=p["clarity_total"],
            share_tv0=p["shares"]["tv0"],
            share_ent0=p["shares"]["ent0"],
            share_tv1=p["shares"]["tv1"],
            share_energy1=p["shares"]["energy1"],
            active_terms="+".join(p["active_terms"]) or "none",
            active_share=p["active_share"],
            effective_clarity_share=p["effective_clarity_share"],
            rounds=p["rounds"],
            lr=p["lr"],
            far_hinge="on (delta .005, weight 1.0)",
            skipped=int(p["skipped"]),
            notes=p["notes"],
        )
        rows.append(row)
    return rows
