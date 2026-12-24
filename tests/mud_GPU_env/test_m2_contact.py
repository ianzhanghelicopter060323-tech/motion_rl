"""Unit tests for M2-C contact classification, replacement timers, non-foot fall detector, and probe_c."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mud_GPU_env.probe_contact import run_probe_c


class TestM2CContactDiagnostics(unittest.TestCase):
    def test_probe_c_all_six_scenarios_pass_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "stage_c"
            rep = run_probe_c(output_dir=out_dir, device="cpu", dt=0.005, water_content=25)
            self.assertTrue(rep["passed"], f"M2-C failed: {rep}")
            out_json = out_dir / "probe_c_contact_reset.json"
            self.assertTrue(out_json.is_file())
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(
                set(loaded["checks"].keys()),
                {
                    "airborne",
                    "static_press",
                    "single_foot_stance",
                    "suction_only_retract",
                    "viscous_negative_without_suction_not_misclassified",
                    "topple_fall",
                    "partial_reset",
                },
            )
            self.assertIn("src/g1_gain/gait.py", loaded["legacy_g1_gain_contact_audit"])

    def test_probe_c_all_water_contents_and_dts(self) -> None:
        """Verify M2-C passes across W25/W35/W45 and dt=5/2.5/1.25 ms with consistent kinematics."""
        with tempfile.TemporaryDirectory() as td:
            for wc in (25, 35, 45):
                for dt in (0.005, 0.0025, 0.00125):
                    out_dir = Path(td) / f"c_w{wc}_dt{int(dt * 1e6)}"
                    rep = run_probe_c(output_dir=out_dir, device="cpu", dt=dt, water_content=wc)
                    failed = [k for k, v in rep["checks"].items() if not v["passed"]]
                    self.assertTrue(rep["passed"], f"W{wc} dt={dt} failed checks={failed} details={rep['checks']}")

    def test_suction_disabled_negative_viscous_not_classified_as_suction_only(self) -> None:
        """Exact regression for R4: suction_enabled=False with F_mud_z < 0 and F_suction_z == 0."""
        import torch
        from mud_GPU_env.batched_foot import BatchedDualFootMudModel
        from mud_GPU_env.contact_diagnostics import classify_mud_contact
        from mud_GPU_env.params import BatchedMudFootConfig, TABLE_S1_VERTICAL

        m = BatchedDualFootMudModel(1, BatchedMudFootConfig(TABLE_S1_VERTICAL[25], suction_enabled=False), dtype=torch.float64)
        p = torch.zeros(1, 2, 3, dtype=torch.float64)
        p[..., 2] = 0.033424
        q = torch.zeros(1, 2, 4, dtype=torch.float64)
        q[..., 0] = 1.0
        v = torch.zeros_like(p)
        v[..., 2] = 0.5
        w = m.step(p, q, v, v * 0.0, 0.005)
        self.assertLess(float(w.F_mud_z[0, 0].item()), -1.0)
        self.assertEqual(float(w.F_suction_z[0, 0].item()), 0.0)
        cls = classify_mud_contact(w)
        self.assertFalse(bool(cls.is_suction_only.any().item()))
        self.assertFalse(bool(cls.is_positive_support.any().item()))
        self.assertTrue(bool(cls.is_submerged.all().item()))


if __name__ == "__main__":
    unittest.main()
