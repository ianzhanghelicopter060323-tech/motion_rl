"""Unit tests for M0 preflight, safety guards, replay command builder, and E3a comparison."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mud_GPU_env import preflight as m0


class TestM0Preflight(unittest.TestCase):
    def test_frozen_manifest_passes(self) -> None:
        res = m0.verify_frozen_manifest(REPO_ROOT)
        self.assertTrue(res["exists"])
        self.assertTrue(res["passed"], f"Frozen manifest errors: {res['errors']}")
        self.assertEqual(len(res["entries"]), 5)
        for e in res["entries"]:
            self.assertEqual(e["status"], "OK")

    def test_output_dir_protects_e3a_and_nonempty(self) -> None:
        e3a_sub = REPO_ROOT / m0.E3A_REF_ROOT_REL / "exp09_m699"
        with self.assertRaises(ValueError):
            m0.validate_output_dir_safety(e3a_sub, allow_overwrite=True)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "keep.txt").write_text("do not overwrite", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                m0.validate_output_dir_safety(p, allow_overwrite=False)
            self.assertEqual(m0.validate_output_dir_safety(p, allow_overwrite=True), p.resolve())

    def test_checkpoint_positive_and_negative_restore_configs_deps(self) -> None:
        """restore_configs requires params/env.pkl and params/agent.json; env.yaml is optional; no agent.yaml."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Positive: env.pkl + agent.json without env.yaml or agent.yaml must pass
            d_ok = root / "ok_no_yaml"
            (d_ok / "params").mkdir(parents=True)
            ckpt_ok = d_ok / "model_699.pt"
            ckpt_ok.write_bytes(b"ckpt-bytes")
            (d_ok / "params" / "env.pkl").write_bytes(b"pkl-bytes")
            (d_ok / "params" / "agent.json").write_text('{"seed": 42, "clip_actions": 100.0}\n', encoding="utf-8")

            info_ok = m0.inspect_checkpoint(ckpt_ok)
            self.assertTrue(info_ok["exists"])
            self.assertTrue(info_ok["env_pkl_exists"])
            self.assertTrue(info_ok["agent_json_exists"])
            self.assertFalse(info_ok["env_yaml_exists"])
            self.assertIsNotNone(info_ok["env_pkl_sha256"])
            self.assertIsNotNone(info_ok["agent_json_sha256"])
            self.assertEqual(info_ok["missing"], [])
            self.assertEqual(info_ok["agent_summary"].get("seed"), 42)

            # Negative 1: missing env.pkl must fail replay dry-run
            d_no_pkl = root / "no_pkl"
            (d_no_pkl / "params").mkdir(parents=True)
            ckpt_no_pkl = d_no_pkl / "model.pt"
            ckpt_no_pkl.write_bytes(b"ckpt-bytes")
            (d_no_pkl / "params" / "agent.json").write_text('{"seed": 42}\n', encoding="utf-8")
            info_no_pkl = m0.inspect_checkpoint(ckpt_no_pkl)
            self.assertFalse(info_no_pkl["env_pkl_exists"])
            self.assertTrue(any("env.pkl" in m for m in info_no_pkl["missing"]))
            rc_no_pkl = m0.main([
                "--mode", "replay",
                "--checkpoint", str(ckpt_no_pkl),
                "--output-dir", str(root / "out_no_pkl"),
                "--dry-run",
            ])
            self.assertNotEqual(rc_no_pkl, 0)

            # Negative 2: missing agent.json (even if agent.yaml exists) must fail
            d_no_json = root / "no_json"
            (d_no_json / "params").mkdir(parents=True)
            ckpt_no_json = d_no_json / "model.pt"
            ckpt_no_json.write_bytes(b"ckpt-bytes")
            (d_no_json / "params" / "env.pkl").write_bytes(b"pkl-bytes")
            (d_no_json / "params" / "agent.yaml").write_text("seed: 42\n", encoding="utf-8")
            info_no_json = m0.inspect_checkpoint(ckpt_no_json)
            self.assertFalse(info_no_json["agent_json_exists"])
            self.assertTrue(any("agent.json" in m for m in info_no_json["missing"]))
            rc_no_json = m0.main([
                "--mode", "replay",
                "--checkpoint", str(ckpt_no_json),
                "--output-dir", str(root / "out_no_json"),
                "--dry-run",
            ])
            self.assertNotEqual(rc_no_json, 0)

    def test_real_archive_checkpoints_dry_run(self) -> None:
        exp09_list = sorted((REPO_ROOT / "runs/archive/g1").glob("09*/seed*/model_699.pt"))
        exp10_list = sorted((REPO_ROOT / "runs/archive/g1").glob("10*/seed*/model_399.pt"))
        if not exp09_list or not exp10_list:
            self.skipTest("Local archive checkpoints not present")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for ckpt, expected_ref, stage in (
                (exp09_list[0], "exp09_m699", "single"),
                (exp09_list[0], "exp09_m699", "baseline4"),
                (exp10_list[0], "exp10_m399", "full4"),
            ):
                rep_json = root / f"rep_{expected_ref}_{stage}.json"
                rc = m0.main([
                    "--mode", "replay",
                    "--checkpoint", str(ckpt),
                    "--output-dir", str(root / f"out_{expected_ref}_{stage}"),
                    "--stage", stage,
                    "--dry-run",
                    "--report-json", str(rep_json),
                ])
                self.assertEqual(rc, 0)
                payload = json.loads(rep_json.read_text(encoding="utf-8"))
                ci = payload["preflight"]["checkpoints"][0]
                self.assertEqual(ci["matched_e3a_ref"], expected_ref)
                self.assertTrue(ci["env_pkl_exists"])
                self.assertTrue(ci["agent_json_exists"])
                self.assertIsNotNone(ci["env_pkl_sha256"])
                self.assertIsNotNone(ci["agent_json_sha256"])
                self.assertEqual(ci["missing"], [])

    def test_manifest_validation_rejects_empty_and_incomplete(self) -> None:
        ok_empty, errs_empty = m0.validate_replay_manifest({"scenarios": []}, [1.0])
        self.assertFalse(ok_empty)
        self.assertTrue(errs_empty)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            npz = p / "steady_1.npz"
            meta = p / "steady_1_meta.json"
            npz.write_bytes(b"x")
            meta.write_text("{}", encoding="utf-8")
            manifest = {
                "scenarios": [
                    {"tag": "steady_1", "npz": str(npz), "meta": str(meta), "validation_passed": True}
                ]
            }
            ok_1, errs_1 = m0.validate_replay_manifest(manifest, [1.0])
            self.assertTrue(ok_1, errs_1)
            ok_missing_speed, errs_m = m0.validate_replay_manifest(manifest, [0.5, 1.0])
            self.assertFalse(ok_missing_speed)
            self.assertTrue(any("steady_0.5" in e for e in errs_m))

    def test_compare_missing_files_fails_and_flags_incomparable(self) -> None:
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand = root / "empty_cand"
            ref = root / "empty_ref"
            cand.mkdir()
            ref.mkdir()
            # Explicit speed missing -> comparable=False and CLI rc != 0
            rep = m0.compare_replay_dirs(cand, ref, speeds=[1.0])
            self.assertFalse(rep["comparable"])
            self.assertEqual(rep["missing_count"], 1)
            rc = m0.main(["--mode", "compare", "--cand-dir", str(cand), "--ref-dir", str(ref), "--speeds", "1.0"])
            self.assertNotEqual(rc, 0)

            # Empty candidate with no speeds -> comparable=False and CLI rc != 0
            rep_empty = m0.compare_replay_dirs(cand, ref, speeds=None)
            self.assertFalse(rep_empty["comparable"])
            rc_empty = m0.main(["--mode", "compare", "--cand-dir", str(cand), "--ref-dir", str(ref)])
            self.assertNotEqual(rc_empty, 0)

    def test_isaaclab_version_dist_vs_release(self) -> None:
        self.assertEqual(m0.classify_isaaclab_version("0.47.2", "v2.3.0"), "match")
        self.assertEqual(m0.classify_isaaclab_version("0.47.2", None), "match")
        self.assertEqual(m0.classify_isaaclab_version("0.45.0", "v2.1.0"), "diff")
        self.assertEqual(m0.classify_isaaclab_version(None, None), "missing")

    def test_speed_rmse_body_frame_yaw90_world_y_motion(self) -> None:
        """Yaw=+90 deg moving along world +y at 1.0 m/s has body forward vx_b=1.0 -> RMSE=0.0."""
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            T, E = 10, 2
            s = (0.5) ** 0.5
            # yaw = +90 deg about +z -> wxyz = [cos(45), 0, 0, sin(45)]
            q = np.tile(np.array([s, 0.0, 0.0, s], dtype=np.float64), (T, E, 1))
            v_w = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float64), (T, E, 1))
            valid = np.ones((T, E), dtype=bool)
            # Mark last 2 substeps invalid with garbage velocity to verify valid mask is respected
            valid[-2:, 1] = False
            v_w[-2:, 1, :] = 999.0

            arrays = {
                "time_s": np.arange(1, T + 1, dtype=np.float64) * 0.005,
                "valid": valid,
                "root_quat_wxyz": q,
                "root_lin_vel_w": v_w,
                "foot_forces_w": np.zeros((T, E, 2, 3), dtype=np.float64),
                "root_pos_w": np.zeros((T, E, 3), dtype=np.float64),
                "foot_pos_w": np.zeros((T, E, 2, 3), dtype=np.float64),
                "joint_pos": np.zeros((T, E, 4), dtype=np.float32),
                "action": np.zeros((T, E, 4), dtype=np.float32),
            }
            np.savez_compressed(d / "steady_1.npz", **arrays)
            meta = {
                "speed_cmd_mps": 1.0,
                "physics_dt_s": 0.005,
                "step_dt_s": 0.02,
                "total_mass_kg_env0": 32.24,
                "completed_envs": 2,
                "checkpoint_sha256": "abc",
            }
            (d / "steady_1_meta.json").write_text(json.dumps(meta), encoding="utf-8")

            rep = m0.compare_replay_dirs(d, d, speeds=[1.0])
            self.assertTrue(rep["comparable"])
            sm = rep["comparisons"][0]["summary_metrics"]
            self.assertAlmostEqual(sm["speed_rmse_candidate_mps"], 0.0, places=6)
            self.assertEqual(sm["valid_physics_substeps_candidate"], T * E - 2)
            self.assertIn("body-frame", sm["speed_rmse_definition"])

    def test_compare_e3a_self_and_cross(self) -> None:
        exp09 = REPO_ROOT / m0.E3A_REF_ROOT_REL / "exp09_m699"
        exp10 = REPO_ROOT / m0.E3A_REF_ROOT_REL / "exp10_m399"
        if not (exp09.is_dir() and exp10.is_dir()):
            self.skipTest("E3a reference datasets not present")
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed in current python")

        self_cmp = m0.compare_replay_dirs(exp09, exp09, speeds=[1.0])
        self.assertTrue(self_cmp["comparable"])
        c0 = self_cmp["comparisons"][0]
        self.assertTrue(c0["compared"])
        self.assertTrue(c0["meta_checks"]["checkpoint_sha256_match"])
        for v in c0["first_substep_max_abs_diff"].values():
            self.assertEqual(v, 0.0)

        cross_cmp = m0.compare_replay_dirs(exp09, exp10, speeds=[1.0])
        self.assertTrue(cross_cmp["comparable"])
        c1 = cross_cmp["comparisons"][0]
        self.assertTrue(c1["compared"])
        self.assertFalse(c1["meta_checks"]["checkpoint_sha256_match"])

    def test_shell_entrypoint_preflight(self) -> None:
        proc = subprocess.run(
            ["bash", str(REPO_ROOT / "script/check_g1_mud.sh"), "--mode", "preflight"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
        self.assertIn("Mud Model V1.0 sha256: PASS", proc.stdout)
        self.assertIn("Diagnostic missing/failed items:", proc.stdout)


if __name__ == "__main__":
    unittest.main()
