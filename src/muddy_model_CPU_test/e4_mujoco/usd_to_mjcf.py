"""Convert official Unitree G1 g1_minimal.usd to MuJoCo MJCF (rigid-ground dynamics, no visual meshes).

Preserves from g1_minimal.usd:
  - All 44 rigid bodies with exact mass, center of mass, diagonal inertia, and principal axes
  - All 6 FixedJoints and 37 RevoluteJoints with exact local frames, axes, and joint limits
  - Exact collision boxes for left_ankle_roll_link/Cube, right_ankle_roll_link/Cube, torso_link/Cube
  - Exact PhysX/IsaacLab BFS 37-joint order mapping vs MuJoCo DFS joint order
  - Default joint positions, armature, base Kp/Kd, effort limits, and soft joint pos limits from env.yaml
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

DEFAULT_USD_PATH = Path("/tmp/g1audit_d912/g1_minimal.usd")

# Exact G1 config from params/env.yaml (identical across exp09_m699 and exp10_m399)
DEFAULT_JOINT_POS_REGEX: List[Tuple[str, float]] = [
    (r".*_hip_pitch_joint", -0.2),
    (r".*_knee_joint", 0.42),
    (r".*_ankle_pitch_joint", -0.23),
    (r".*_elbow_pitch_joint", 0.87),
    (r"left_shoulder_roll_joint", 0.16),
    (r"left_shoulder_pitch_joint", 0.35),
    (r"right_shoulder_roll_joint", -0.16),
    (r"right_shoulder_pitch_joint", 0.35),
    (r"left_one_joint", 1.0),
    (r"right_one_joint", -1.0),
    (r"left_two_joint", 0.52),
    (r"right_two_joint", -0.52),
]

ACTUATOR_SPECS = [
    {
        "group": "legs",
        "patterns": [r".*_hip_yaw_joint", r".*_hip_roll_joint", r".*_hip_pitch_joint", r".*_knee_joint", r"torso_joint"],
        "effort_limit": 300.0,
        "stiffness": [(r".*_hip_yaw_joint", 150.0), (r".*_hip_roll_joint", 150.0), (r".*_hip_pitch_joint", 200.0), (r".*_knee_joint", 200.0), (r"torso_joint", 200.0)],
        "damping": [(r".*", 5.0)],
        "armature": [(r".*", 0.01)],
    },
    {
        "group": "feet",
        "patterns": [r".*_ankle_pitch_joint", r".*_ankle_roll_joint"],
        "effort_limit": 20.0,
        "stiffness": [(r".*", 20.0)],
        "damping": [(r".*", 2.0)],
        "armature": [(r".*", 0.01)],
    },
    {
        "group": "arms",
        "patterns": [
            r".*_shoulder_pitch_joint", r".*_shoulder_roll_joint", r".*_shoulder_yaw_joint",
            r".*_elbow_pitch_joint", r".*_elbow_roll_joint",
            r".*_five_joint", r".*_three_joint", r".*_six_joint", r".*_four_joint",
            r".*_zero_joint", r".*_one_joint", r".*_two_joint",
        ],
        "effort_limit": 300.0,
        "stiffness": [(r".*", 40.0)],
        "damping": [(r".*", 10.0)],
        "armature": [(r".*_shoulder_.*", 0.01), (r".*_elbow_.*", 0.01), (r".*", 0.001)],
    },
]


def _match_regex_table(name: str, table: List[Tuple[str, float]], default: float = 0.0) -> float:
    for pat, val in table:
        if re.fullmatch(pat, name):
            return float(val)
    return float(default)


def resolve_joint_actuator_params(joint_name: str) -> Dict[str, float]:
    for spec in ACTUATOR_SPECS:
        if any(re.fullmatch(pat, joint_name) for pat in spec["patterns"]):
            return {
                "group": spec["group"],
                "effort_limit": float(spec["effort_limit"]),
                "kp": _match_regex_table(joint_name, spec["stiffness"]),
                "kd": _match_regex_table(joint_name, spec["damping"]),
                "armature": _match_regex_table(joint_name, spec["armature"]),
            }
    raise ValueError(f"Joint {joint_name} did not match any actuator group")


def _quat_to_rotmat_wxyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    if q[0] < 0.0:
        q = -q
    return q


def _gf_quat_wxyz(q) -> np.ndarray:
    im = q.GetImaginary()
    return np.array([float(q.GetReal()), float(im[0]), float(im[1]), float(im[2])], dtype=np.float64)


def _fmt(arr) -> str:
    return " ".join(f"{float(v):.8g}" for v in arr)


def convert_g1_usd_to_mjcf(
    usd_path: Path,
    xml_out_path: Path,
    meta_out_path: Path,
    soft_limit_factor: float = 0.9,
) -> Dict[str, Any]:
    usd_sha256 = hashlib.sha256(usd_path.read_bytes()).hexdigest()
    stage = Usd.Stage.Open(str(usd_path))

    # 1. Collect rigid bodies + mass/inertia + collision boxes
    bodies: Dict[str, Dict[str, Any]] = {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bname = prim.GetName()
            m_api = UsdPhysics.MassAPI(prim)
            mass = float(m_api.GetMassAttr().Get() or 0.0)
            com = m_api.GetCenterOfMassAttr().Get()
            com_arr = np.array([float(com[0]), float(com[1]), float(com[2])]) if com is not None else np.zeros(3)
            if not np.all(np.isfinite(com_arr)):
                com_arr = np.zeros(3)
            diag = m_api.GetDiagonalInertiaAttr().Get()
            diag_arr = np.array([float(diag[0]), float(diag[1]), float(diag[2])]) if diag is not None else np.array([1e-6, 1e-6, 1e-6])
            if not np.all(np.isfinite(diag_arr)):
                diag_arr = np.array([1e-6, 1e-6, 1e-6])
            # Clamp near-zero inertias to MuJoCo positive minimum
            diag_arr = np.maximum(diag_arr, 1e-7)
            paxes = m_api.GetPrincipalAxesAttr().Get()
            pquat = _gf_quat_wxyz(paxes) if paxes is not None else np.array([1.0, 0.0, 0.0, 0.0])
            if np.linalg.norm(pquat) < 1e-9:
                pquat = np.array([1.0, 0.0, 0.0, 0.0])
            else:
                pquat /= np.linalg.norm(pquat)
            bodies[bname] = {
                "path": str(prim.GetPath()),
                "mass": max(mass, 1e-6),
                "raw_mass": mass,
                "com": com_arr,
                "diaginertia": diag_arr,
                "iquat": pquat,
                "colliders": [],
            }

    # Extract exact box bounds of all CollisionAPI meshes (the 3 Cubes: L/R sole + torso)
    sole_box_local: Dict[str, Any] = {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            parent_name = prim.GetParent().GetName()
            if parent_name not in bodies:
                continue
            mesh = UsdGeom.Mesh(prim)
            pts = mesh.GetPointsAttr().Get()
            xf = UsdGeom.Xformable(prim).GetLocalTransformation()
            pts_parent = np.array([list(xf.Transform(Gf.Vec3d(p[0], p[1], p[2]))) for p in pts], dtype=np.float64)
            mn = pts_parent.min(axis=0)
            mx = pts_parent.max(axis=0)
            center = 0.5 * (mn + mx)
            half = 0.5 * (mx - mn)
            bodies[parent_name]["colliders"].append({
                "name": f"{parent_name}_{prim.GetName()}",
                "center": center,
                "half": half,
                "min": mn,
                "max": mx,
            })
            if "ankle_roll" in parent_name:
                sole_box_local[parent_name] = {
                    "min": mn.tolist(), "max": mx.tolist(),
                    "center": center.tolist(), "half": half.tolist(),
                }

    # 2. Collect all FixedJoint & RevoluteJoint connections
    children_map: Dict[str, List[Dict[str, Any]]] = {}
    for prim in stage.Traverse():
        is_rev = prim.IsA(UsdPhysics.RevoluteJoint)
        is_fix = prim.IsA(UsdPhysics.FixedJoint)
        if not (is_rev or is_fix):
            continue
        j = UsdPhysics.Joint(prim)
        b0 = [str(p).split("/")[-1] for p in j.GetBody0Rel().GetTargets()]
        b1 = [str(p).split("/")[-1] for p in j.GetBody1Rel().GetTargets()]
        if not b0 or not b1:
            continue
        p0 = j.GetLocalPos0Attr().Get()
        q0 = j.GetLocalRot0Attr().Get()
        p1 = j.GetLocalPos1Attr().Get()
        q1 = j.GetLocalRot1Attr().Get()
        p0_arr = np.array([float(p0[0]), float(p0[1]), float(p0[2])], dtype=np.float64)
        p1_arr = np.array([float(p1[0]), float(p1[1]), float(p1[2])], dtype=np.float64)
        q0_arr = _gf_quat_wxyz(q0)
        q1_arr = _gf_quat_wxyz(q1)

        R0 = _quat_to_rotmat_wxyz(q0_arr)
        R1 = _quat_to_rotmat_wxyz(q1_arr)
        # Body1 pose in Body0 frame at zero joint angle: T_{0->1} = T_{0->J} * inv(T_{1->J})
        R_01 = R0 @ R1.T
        t_01 = p0_arr - R_01 @ p1_arr
        q_01 = _rotmat_to_quat_wxyz(R_01)

        jinfo: Dict[str, Any] = {
            "name": prim.GetName(),
            "parent": b0[0],
            "child": b1[0],
            "is_revolute": bool(is_rev),
            "body_pos": t_01,
            "body_quat": q_01,
            "joint_pos_in_child": p1_arr,
        }
        if is_rev:
            rj = UsdPhysics.RevoluteJoint(prim)
            ax_tok = rj.GetAxisAttr().Get()
            ax_map = {"X": np.array([1.0, 0.0, 0.0]), "Y": np.array([0.0, 1.0, 0.0]), "Z": np.array([0.0, 0.0, 1.0])}
            ax_child = R1 @ ax_map[ax_tok]
            lo_deg = float(rj.GetLowerLimitAttr().Get())
            hi_deg = float(rj.GetUpperLimitAttr().Get())
            jinfo["axis_in_child"] = ax_child / np.linalg.norm(ax_child)
            jinfo["range_rad"] = (math.radians(lo_deg), math.radians(hi_deg))
            jinfo["actuator"] = resolve_joint_actuator_params(prim.GetName())
        children_map.setdefault(b0[0], []).append(jinfo)

    # 3. Compute exact PhysX/IsaacLab BFS joint order from pelvis
    isaac_joint_order: List[str] = []
    joint_info_by_name: Dict[str, Dict[str, Any]] = {}
    q_bfs = deque(["pelvis"])
    visited_bfs = {"pelvis"}
    while q_bfs:
        u = q_bfs.popleft()
        for edge in children_map.get(u, []):
            v = edge["child"]
            if v not in visited_bfs:
                visited_bfs.add(v)
                if edge["is_revolute"]:
                    isaac_joint_order.append(edge["name"])
                    joint_info_by_name[edge["name"]] = edge
                q_bfs.append(v)

    if len(isaac_joint_order) != 37:
        raise RuntimeError(f"Expected 37 revolute joints in BFS, got {len(isaac_joint_order)}")

    # 4. Build MuJoCo MJCF XML (DFS traversal from pelvis)
    mjcf_joint_order: List[str] = []
    mujoco_el = ET.Element("mujoco", model="unitree_g1_minimal_rigid")
    ET.SubElement(mujoco_el, "compiler", angle="radian", inertiafromgeom="false")
    ET.SubElement(
        mujoco_el, "option",
        timestep="0.005", gravity="0 0 -9.81",
        integrator="implicitfast", iterations="50", ls_iterations="20",
    )

    default_el = ET.SubElement(mujoco_el, "default")
    ET.SubElement(default_el, "joint", limited="true", damping="0.0")
    ET.SubElement(default_el, "geom", condim="3", contype="0", conaffinity="0", friction="0.8 0.005 0.0001")

    worldbody = ET.SubElement(mujoco_el, "worldbody")
    ET.SubElement(
        worldbody, "geom",
        name="ground", type="plane", size="100 100 0.1",
        contype="1", conaffinity="1", friction="0.8 0.005 0.0001",
        solref="0.01 1.0", solimp="0.95 0.99 0.001",
    )

    def _add_body_recursive(parent_xml: ET.Element, bname: str, pos: np.ndarray, quat: np.ndarray, edge: Optional[Dict[str, Any]]) -> None:
        b = bodies[bname]
        b_el = ET.SubElement(parent_xml, "body", name=bname, pos=_fmt(pos), quat=_fmt(quat))
        ET.SubElement(
            b_el, "inertial",
            pos=_fmt(b["com"]),
            quat=_fmt(b["iquat"]),
            mass=f"{b['mass']:.8g}",
            diaginertia=_fmt(b["diaginertia"]),
        )
        if edge is None:
            ET.SubElement(b_el, "freejoint", name="root_freejoint")
        elif edge["is_revolute"]:
            act = edge["actuator"]
            lo, hi = edge["range_rad"]
            ET.SubElement(
                b_el, "joint",
                name=edge["name"], type="hinge",
                pos=_fmt(edge["joint_pos_in_child"]),
                axis=_fmt(edge["axis_in_child"]),
                range=f"{lo:.8g} {hi:.8g}",
                armature=f"{act['armature']:.8g}",
            )
            mjcf_joint_order.append(edge["name"])

        for col in b["colliders"]:
            ET.SubElement(
                b_el, "geom",
                name=col["name"], type="box",
                pos=_fmt(col["center"]),
                size=_fmt(col["half"]),
                contype="1", conaffinity="1",
                friction="0.8 0.005 0.0001",
                solref="0.01 1.0", solimp="0.95 0.99 0.001",
            )

        for ch_edge in children_map.get(bname, []):
            _add_body_recursive(b_el, ch_edge["child"], ch_edge["body_pos"], ch_edge["body_quat"], ch_edge)

    _add_body_recursive(worldbody, "pelvis", np.array([0.0, 0.0, 0.74]), np.array([1.0, 0.0, 0.0, 0.0]), None)

    # Implicit PD actuators matching PhysX ImplicitActuator (integrated implicitly by implicitfast)
    # force = kp * ctrl - kp * q - kd * dq, clamped to [-effort_limit, +effort_limit]
    actuator_el = ET.SubElement(mujoco_el, "actuator")
    for jname in mjcf_joint_order:
        act = joint_info_by_name[jname]["actuator"]
        eff = act["effort_limit"]
        kp = act["kp"]
        kd = act["kd"]
        ET.SubElement(
            actuator_el, "general",
            name=f"pd_{jname}", joint=jname,
            dyntype="none", gaintype="fixed", biastype="affine",
            gainprm=f"{kp:.8g} 0 0",
            biasprm=f"0 {-kp:.8g} {-kd:.8g}",
            forcelimited="true", forcerange=f"{-eff:.8g} {eff:.8g}",
        )

    ET.indent(mujoco_el, space="  ")
    xml_out_path.parent.mkdir(parents=True, exist_ok=True)
    xml_out_path.write_text(ET.tostring(mujoco_el, encoding="unicode"), encoding="utf-8")

    # 5. Build IsaacLab-order metadata arrays & exact BFS<->DFS index maps
    mj_idx_by_name = {n: i for i, n in enumerate(mjcf_joint_order)}
    isaac_to_mj = [mj_idx_by_name[n] for n in isaac_joint_order]
    isaac_idx_by_name = {n: i for i, n in enumerate(isaac_joint_order)}
    mj_to_isaac = [isaac_idx_by_name[n] for n in mjcf_joint_order]

    default_pos = [_match_regex_table(n, DEFAULT_JOINT_POS_REGEX, 0.0) for n in isaac_joint_order]
    base_kp = [joint_info_by_name[n]["actuator"]["kp"] for n in isaac_joint_order]
    base_kd = [joint_info_by_name[n]["actuator"]["kd"] for n in isaac_joint_order]
    effort_limits = [joint_info_by_name[n]["actuator"]["effort_limit"] for n in isaac_joint_order]
    hard_low = [joint_info_by_name[n]["range_rad"][0] for n in isaac_joint_order]
    hard_high = [joint_info_by_name[n]["range_rad"][1] for n in isaac_joint_order]
    soft_low = [0.5 * (lo + hi) - 0.5 * (hi - lo) * soft_limit_factor for lo, hi in zip(hard_low, hard_high)]
    soft_high = [0.5 * (lo + hi) + 0.5 * (hi - lo) * soft_limit_factor for lo, hi in zip(hard_low, hard_high)]
    lower_ids = [
        i for i, n in enumerate(isaac_joint_order)
        if re.fullmatch(r"(left|right)_(hip_(yaw|roll|pitch)|knee|ankle_(pitch|roll))_joint", n)
    ]

    total_mass = sum(b["raw_mass"] for b in bodies.values())
    meta = {
        "usd_path": str(usd_path),
        "usd_sha256": usd_sha256,
        "xml_path": str(xml_out_path),
        "num_bodies": len(bodies),
        "num_joints": len(isaac_joint_order),
        "total_mass_kg": round(total_mass, 6),
        "init_root_pos": [0.0, 0.0, 0.74],
        "init_root_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        "physics_dt_s": 0.005,
        "decimation": 4,
        "step_dt_s": 0.02,
        "isaac_joint_order": isaac_joint_order,
        "mjcf_joint_order": mjcf_joint_order,
        "isaac_to_mj": isaac_to_mj,
        "mj_to_isaac": mj_to_isaac,
        "lower_limb_gain_ids_isaac": lower_ids,
        "default_joint_pos_isaac": default_pos,
        "base_kp_isaac": base_kp,
        "base_kd_isaac": base_kd,
        "effort_limits_isaac": effort_limits,
        "hard_joint_pos_low_isaac": hard_low,
        "hard_joint_pos_high_isaac": hard_high,
        "soft_joint_pos_low_isaac": soft_low,
        "soft_joint_pos_high_isaac": soft_high,
        "sole_box_local": sole_box_local,
    }
    meta_out_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert official G1 g1_minimal.usd to MuJoCo MJCF.")
    parser.add_argument("--usd", type=Path, default=DEFAULT_USD_PATH)
    parser.add_argument("--xml-out", type=Path, default=Path(__file__).resolve().parent / "generated" / "g1_minimal_rigid.xml")
    parser.add_argument("--meta-out", type=Path, default=Path(__file__).resolve().parent / "generated" / "g1_mjcf_meta.json")
    args = parser.parse_args()
    meta = convert_g1_usd_to_mjcf(args.usd, args.xml_out, args.meta_out)
    print(json.dumps({
        "xml_path": meta["xml_path"],
        "num_bodies": meta["num_bodies"],
        "num_joints": meta["num_joints"],
        "total_mass_kg": meta["total_mass_kg"],
        "lower_limb_gain_ids_isaac": meta["lower_limb_gain_ids_isaac"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
