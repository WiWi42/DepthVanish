# Pre-scale-multiplex probes (legacy)

These are the earlier diagnostic probes (before the D0/D1/D2/D3 scale-multiplex line was
organised). They are kept runnable because the active existence review reuses their physical
facts and negative history.

| group | files | related background |
|---|---|---|
| structural/mechanism | `structural_probe.py/.SETUP.md`, `mechanism_probe.py/.SETUP.md`, `carrier_ablations.py/.SETUP.md` | `docs/background/far_range_experiments/`, `docs/background/far_range_design.md` |
| interval/geometry | `interval_boards.py`, `interval_probe.py/.SETUP.md`, `interval_scan.py/.SETUP.md`, `geometry_probe.py/.SETUP.md` | `docs/background/far_range_experiments/`, `docs/background/faithful_forward.md` |
| E1/E3/faithful-forward checks | `k_audit.py/.SETUP.md`, `forward_selfcheck.py/.SETUP.md`, `physical_eval.py/.SETUP.md`, `sampling_audit.py/.SETUP.md` | `docs/background/faithful_forward.md` |
| board/physical robustness | `board_roster.py/.SETUP.md`, `robustness_probe.py/.SETUP.md` | `docs/background/bandwidth_cap_*.md` |
| old design launch | `launch_design_2gpu.sh` | `docs/background/far_range_experiments/` |

- Repository root: each Python script uses `Path(__file__).resolve().parents[3]`.
- Results remain under `results/temporal/<probe>/...`; they were not moved by the docs
  reorganisation.
- These probes are **historical evidence**, not the active plan. The active line is in
  [`../scale_multiplex/README.md`](../scale_multiplex/README.md).
