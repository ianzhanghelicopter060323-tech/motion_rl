"""Unit tests for E4 G1 USD->MJCF conversion and CPU MuJoCo rigid-ground policy replay.

Runnable via either `python -m unittest -v test_e4_mujoco.py` or `pytest -v test_e4_mujoco.py`.
"""

import math
from pathlib import Path
import sys
import tempfile
import unittest

import mujoco
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from policy_replay import run_rigid_replay
from usd_to_mjcf import DEFAULT_USD_PATH, convert_g1_usd_to_mjcf

CKPT_EXP10 = Path("/home/ian/motion_rl/runs/archive/g1/10-g1-gait-refinement/seed42_20261213-212640/model_399.pt")


class TestE4MujocoRigid(unittest.TestCase):
    def test_usd_to_mjcf_mass_joints_sole_and_bfs_map(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            xml_p = tmp_path / "g1.xml"
            meta_p = tmp_path / "g1_meta.json"
            meta = convert_g1_usd_to_mjcf(DEFAULT_USD_PATH, xml_p, meta_p)

            self.assertEqual(meta["num_bodies"], 44)
            self.assertEqual(meta["num_joints"], 37)
            self.assertTrue(math.isclose(meta["total_mass_kg"], 32.238927, rel_tol=1e-6))
            self.assertEqual(len(meta["lower_limb_gain_ids_isaac"]), 12)
            self.assertEqual(meta["isaac_joint_order"][0], "left_hip_pitch_joint")
            self.assertEqual(meta["isaac_joint_order"][1], "right_hip_pitch_joint")
            self.assertEqual(meta["isaac_joint_order"][2], "torso_joint")

            l_sole = meta["sole_box_local"]["left_ankle_roll_link"]
            self.assertTrue(math.isclose(l_sole["min"][0], -0.06563756, abs_tol=1e-6))
            self.assertTrue(math.isclose(l_sole["max"][0], 0.13747166, abs_tol=1e-6))
            self.assertTrue(math.isclose(l_sole["min"][2], -0.034424, abs_tol=1e-6))

            m = mujoco.MjModel.from_xml_path(str(xml_p))
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            self.assertTrue(bool(np.all(np.isfinite(d.qacc))))
            self.assertTrue(math.isclose(float(np.sum(m.body_mass)), 32.238927, rel_tol=1e-5))

    def test_rigid_replay_walks_stably_with_tight_newton_closure(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            xml_p = tmp_path / "g1.xml"
            meta_p = tmp_path / "g1_meta.json"
            convert_g1_usd_to_mjcf(DEFAULT_USD_PATH, xml_p, meta_p)

            res = run_rigid_replay(
                xml_path=xml_p, meta_path=meta_p, ckpt_path=CKPT_EXP10,
                cmd_vx=1.0, duration_s=4.0, npz_out=tmp_path / "steady_1.npz",
            )
            self.assertFalse(res["terminated"])
            self.assertEqual(res["survived_s"], 4.0)
            self.assertGreaterEqual(res["steady_mean_vx_b_mps"], 0.85)
            self.assertLessEqual(res["steady_mean_vx_b_mps"], 1.15)
            self.assertGreaterEqual(res["steady_mean_root_z_m"], 0.65)
            self.assertLessEqual(res["steady_mean_root_z_m"], 0.78)
            # Peak impact Fz is ~1800 N, mg is 316 N; < 15 N (~3% mg) proves exact force/COM alignment
            self.assertLess(res["newton_bwd_rms_steady_N"], 15.0)
            self.assertTrue((tmp_path / "steady_1.npz").exists())
            self.assertTrue((tmp_path / "steady_1_meta.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
