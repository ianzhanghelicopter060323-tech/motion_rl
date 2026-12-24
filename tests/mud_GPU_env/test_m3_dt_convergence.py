"""Unit tests for M3 Stage 1 dt convergence analyzer, integrity checks, R1 regressions, and M2 NPZ audit."""

from __future__ import annotations

import math
import py_compile
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mud_GPU_env.dt_convergence import (
    evaluate_dt_convergence,
    load_and_validate_dt_npz,
)


def _write_synth_npz(
    path: Path,
    dt_s: float,
    sink_amp_m: float,
    peak_F_N: float,
    pelvis_end_m: float = 0.70,
    osc_amp_N: float = 2.0,
    nan_idx: int | None = None,
    init_force_N: float = 0.0,
    drop_last: int = 0,
    viscous_mode: str = "raw_d4a",
    mud_dtype: str = "float32",
    water_content: int = 25,
    solver_pos_iters: int = -1,
    make_2d_fz: bool = False,
    make_1d_dt: bool = False,
) -> Path:
    n = int(round(0.40 / dt_s))
    t = np.arange(1, n + 1, dtype=np.float64) * dt_s
    fz = peak_F_N * (1.0 - np.exp(-t / 0.05)) + osc_amp_N * np.sin(2.0 * math.pi * 25.0 * t)
    fz[0] = init_force_N
    sk = sink_amp_m * (1.0 - np.exp(-t / 0.08))
    sk[0] = 0.0
    pz = 0.72 - (0.72 - pelvis_end_m) * (t / 0.40)
    if nan_idx is not None:
        fz[nan_idx] = float("nan")
    if drop_last > 0:
        t, fz, sk, pz = t[:-drop_last], fz[:-drop_last], sk[:-drop_last], pz[:-drop_last]
    if make_2d_fz:
        fz = fz[:, None]
    dt_arr = np.asarray([dt_s], dtype=np.float64) if make_1d_dt else np.asarray(dt_s, dtype=np.float64)
    np.savez_compressed(
        path,
        time_s=t,
        dt_s=dt_arr,
        F_mud_z_total_N=fz,
        max_sinkage_m=sk,
        pelvis_z_rel_m=pz,
        meta_viscous_mode=np.asarray(viscous_mode),
        meta_mud_dtype=np.asarray(mud_dtype),
        meta_water_content_pct=np.asarray(water_content, dtype=np.int64),
        meta_solver_pos_iters=np.asarray(solver_pos_iters, dtype=np.int64),
        meta_solver_vel_iters=np.asarray(-1, dtype=np.int64),
    )
    return path


class TestM3DtConvergence(unittest.TestCase):
    def test_integrity_rejects_truncated_2d_nonscalar_nan_and_bad_init(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # R1: dropping even 1 last frame must be rejected
            p_trunc = _write_synth_npz(root / "trunc.npz", 0.0003125, 0.015, 350.0, drop_last=1)
            with self.assertRaises(ValueError):
                load_and_validate_dt_npz(p_trunc)

            # R1: 2D array or non-scalar dt_s must be rejected
            p_2d = _write_synth_npz(root / "two_d.npz", 0.005, 0.015, 350.0, make_2d_fz=True)
            with self.assertRaises(ValueError):
                load_and_validate_dt_npz(p_2d)

            p_1d_dt = _write_synth_npz(root / "vec_dt.npz", 0.005, 0.015, 350.0, make_1d_dt=True)
            with self.assertRaises(ValueError):
                load_and_validate_dt_npz(p_1d_dt)

            p_nan = _write_synth_npz(root / "nan.npz", 0.005, 0.015, 350.0, nan_idx=10)
            with self.assertRaises(ValueError):
                load_and_validate_dt_npz(p_nan)

            p_bad_init = _write_synth_npz(root / "bad_init.npz", 0.005, 0.015, 350.0, init_force_N=9.6)
            with self.assertRaises(ValueError):
                load_and_validate_dt_npz(p_bad_init)

    def test_rejects_mixed_configs_and_non_halving_refs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = _write_synth_npz(root / "a.npz", 0.0025, 0.016, 360.0, viscous_mode="raw_d4a")
            b = _write_synth_npz(root / "b.npz", 0.00125, 0.016, 360.0, viscous_mode="implicit_06kg")
            with self.assertRaises(ValueError):
                evaluate_dt_convergence([a, b])

            c = _write_synth_npz(root / "c.npz", 0.00125, 0.016, 360.0, mud_dtype="float64")
            with self.assertRaises(ValueError):
                evaluate_dt_convergence([a, c])

            d = _write_synth_npz(root / "d.npz", 0.00125, 0.016, 360.0, water_content=35)
            with self.assertRaises(ValueError):
                evaluate_dt_convergence([a, d])

            e = _write_synth_npz(root / "e.npz", 0.00125, 0.016, 360.0, solver_pos_iters=8)
            with self.assertRaises(ValueError):
                evaluate_dt_convergence([a, e])

            # Non-halving sequence (5 -> 1.25 -> 0.3125 ms, ratio=4 != 2) must NOT be evaluable/converged
            g0 = _write_synth_npz(root / "g0.npz", 0.005, 0.0160, 360.0)
            g1 = _write_synth_npz(root / "g1.npz", 0.00125, 0.0161, 360.0)
            g2 = _write_synth_npz(root / "g2.npz", 0.0003125, 0.0162, 360.0)
            rep_nh = evaluate_dt_convergence([g0, g1, g2])
            self.assertFalse(rep_nh["overall_converged"])
            self.assertFalse(rep_nh["candidate_evaluations"][0]["evaluable"])

    def test_requires_two_halved_refs_and_checks_ref_std(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Successive halving: 2.5 -> 1.25 -> 0.625 -> 0.3125 ms
            q0 = _write_synth_npz(root / "q0.npz", 0.0025, 0.0120, 420.0, osc_amp_N=80.0)
            q1 = _write_synth_npz(root / "q1.npz", 0.00125, 0.0158, 362.0, osc_amp_N=5.0)
            q2 = _write_synth_npz(root / "q2.npz", 0.000625, 0.0162, 360.0, osc_amp_N=3.0)
            q3 = _write_synth_npz(root / "q3.npz", 0.0003125, 0.0164, 359.0, osc_amp_N=2.0)
            rep = evaluate_dt_convergence([q0, q1, q2, q3])
            self.assertTrue(rep["overall_converged"])
            self.assertEqual(rep["recommended_dt_ms"], 1.25)

            # If a finer ref oscillates (> 40 N std), candidate MUST fail
            q3_noisy = _write_synth_npz(root / "q3_noisy.npz", 0.0003125, 0.0164, 359.0, osc_amp_N=80.0)
            rep_noisy = evaluate_dt_convergence([q1, q2, q3_noisy])
            self.assertFalse(rep_noisy["overall_converged"])
            self.assertIn("reference_last_0p2s_std_le_40N", rep_noisy["candidate_evaluations"][0]["failed_reasons"])

    def test_existing_m2_and_truncated_regression(self) -> None:
        trunc = REPO_ROOT / "runs/g1_mud/m3_d71ea9/truncated.npz"
        if trunc.is_file():
            with self.assertRaises(ValueError):
                load_and_validate_dt_npz(trunc)

        m2_files = [
            REPO_ROOT / "runs/m2_ad2917/b2/subtasks/diag_raw_d4a_dt5ms.npz",
            REPO_ROOT / "runs/m2_ad2917/b2/subtasks/diag_raw_d4a_dt2.5ms.npz",
            REPO_ROOT / "runs/m2_ad2917/b2/subtasks/diag_raw_d4a_dt1.25ms.npz",
            REPO_ROOT / "runs/m2_ad2917/fine/diag_raw_d4a_dt0.625ms.npz",
            REPO_ROOT / "runs/m2_ad2917/fine/diag_raw_d4a_dt0.3125ms.npz",
        ]
        if not all(p.is_file() for p in m2_files):
            self.skipTest("M2 NPZ reference series not present")
        rep = evaluate_dt_convergence(m2_files)
        self.assertEqual(rep["num_series"], 5)
        self.assertFalse(rep["overall_converged"])
        self.assertIsNone(rep["recommended_dt_ms"])
        self.assertEqual(rep["config_signature"]["viscous_mode"], "raw_d4a")

    def test_dt_runner_compiles_cleanly(self) -> None:
        py_compile.compile(str(REPO_ROOT / "src/mud_GPU_env/dt_runner.py"), doraise=True)


if __name__ == "__main__":
    unittest.main()
