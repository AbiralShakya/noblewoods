"""Single reproducible entrypoint running Day 1 through Day 4 simulations, Spectre exports, and plots."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_day1, run_day2_research, run_day3_codesign, run_day4_frontier, run_day5_frontier


def main() -> None:
    print("=== Running Day 1: 45nm BSIM4 Calibration, Spectre Export & Dual-Roofline Baselines ===")
    run_day1.main()
    print("\n=== Running Day 2: StrongARM SPICE Crossover, Iso-Scaling & Grounding ===")
    run_day2_research.main()
    print("\n=== Running Day 3: 2.5D Interposer SPICE, 2D Layouts & Iso-100mm2 Co-Design ===")
    run_day3_codesign.main()
    print("\n=== Running Day 4: Receiver Zoo, Domino SPICE, C_T Matrix, 3D-DRAM, Collectives & Muon ===")
    run_day4_frontier.main()
    print("\n=== Running Day 5: PVT Corners, Seq Capture FFs, Real Qwen3 C_T, Power Pareto & Sparse Muon ===")
    run_day5_frontier.main()

    print("\n=== Running Full Verification Test Suite ===")
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
