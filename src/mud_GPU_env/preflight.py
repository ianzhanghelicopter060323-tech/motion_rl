"""M0 preflight diagnostic, rigid-ground G1 replay runner, and E3a comparator.

Entrypoint:
    bash script/check_g1_mud.sh --mode preflight [options]
    bash lets_go.sh -- bash script/check_g1_mud.sh --mode preflight --isaac-preflight
    bash lets_go.sh -- bash script/check_g1_mud.sh --mode replay \
        --checkpoint <path/to/model.pt> --output-dir <new_dir> \
        --stage single [--ref-dir runs/muddy_model_CPU_results/E1_E5/E3a_server_loads/exp09_m699]

This module does NOT hardcode server paths, GPU models, or credentials.
It reuses `script/collect_g1_mud_loads.sh` and `validate_g1_loads.py` without
modifying any frozen CPU files, old entrypoints, or existing datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_MANIFEST_REL = Path("src/muddy_model_CPU_test/mud_model_v1.sha256")
E3A_REF_ROOT_REL = Path("runs/muddy_model_CPU_results/E1_E5/E3a_server_loads")
COLLECT_SCRIPT_REL = Path("script/collect_g1_mud_loads.sh")
G1_BASELINE_SCRIPT_REL = Path("script/g1_baseline.sh")

# Reference baseline versions recorded in G1_MUD_ISAAC_PLAN.md (comparison starting point).
# Note: Isaac Lab git release v2.3.0 ships Python distribution metadata version 0.47.2.
BASELINE_VERSIONS: Dict[str, str] = {
    "python": "3.11",
    "torch": "2.7",
    "isaacsim": "5.1.0",
    "isaaclab": "2.3.0",
    "rsl-rl-lib": "3.0.1",
}
ISAACLAB_BASELINE_DIST = "0.47.2"

# Known E3a reference checkpoint hashes from runs/muddy_model_CPU_results/E1_E5/E3a_server_loads
KNOWN_E3A_CHECKPOINTS: Dict[str, str] = {
    "exp09_m699": "059fd60cb5aec9ad51f8690175df09723a552b844edd9ca3bd4e572016b79dc5",
    "exp10_m399": "e37876ef18944fb1a7cb0595b812f1fcc11d3a70a50c160d374362ddfcd244ed",
}

STAGE_PRESETS: Dict[str, Dict[str, Any]] = {
    "single": {"num_envs": 1, "duration": 8.0, "speeds": [1.0], "seed": 42},
    "baseline4": {"num_envs": 4, "duration": 8.0, "speeds": [1.0], "seed": 42},
    "full4": {"num_envs": 4, "duration": 8.0, "speeds": [0.5, 1.0, 2.0], "seed": 42},
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_cmd(cmd: Sequence[str], cwd: Optional[Path] = None, timeout: int = 30) -> Dict[str, Any]:
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except FileNotFoundError:
        return {"ok": False, "returncode": 127, "stdout": "", "stderr": f"Command not found: {cmd[0]}"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": 124, "stdout": "", "stderr": f"Command timed out after {timeout}s"}


def _ver_matches(actual: Optional[str], expected: Optional[str]) -> bool:
    if not actual or not expected:
        return False
    a = actual.lstrip("v")
    e = expected.lstrip("v")
    return a == e or a.startswith(e + ".") or a.startswith(e + "+") or a.startswith(e + "-")


def _detect_isaaclab_release() -> Optional[str]:
    """Best-effort detection of Isaac Lab repo release/git tag distinct from dist version (e.g., 0.47.2)."""
    try:
        spec = importlib.util.find_spec("isaaclab")
    except Exception:
        return None
    if spec is None or not spec.origin:
        return None
    p = Path(spec.origin).resolve()
    for parent in p.parents:
        ver_file = parent / "VERSION"
        if ver_file.is_file():
            txt = ver_file.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                return txt
        if (parent / ".git").exists():
            tag = _run_cmd(["git", "describe", "--tags", "--exact-match"], cwd=parent, timeout=5)
            if tag["ok"] and tag["stdout"]:
                return tag["stdout"]
            desc = _run_cmd(["git", "describe", "--tags"], cwd=parent, timeout=5)
            if desc["ok"] and desc["stdout"]:
                return desc["stdout"]
            break
    return None


def classify_isaaclab_version(dist_version: Optional[str], release_version: Optional[str]) -> str:
    """Classify Isaac Lab status distinguishing git release v2.3.0 from Python dist 0.47.2."""
    if dist_version is None:
        return "missing"
    if _ver_matches(release_version, BASELINE_VERSIONS["isaaclab"]):
        return "match"
    if _ver_matches(dist_version, ISAACLAB_BASELINE_DIST) or _ver_matches(dist_version, BASELINE_VERSIONS["isaaclab"]):
        return "match"
    return "diff"


def verify_frozen_manifest(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    manifest_path = repo_root / FROZEN_MANIFEST_REL
    result: Dict[str, Any] = {
        "manifest_path": str(manifest_path),
        "exists": manifest_path.is_file(),
        "passed": False,
        "entries": [],
        "errors": [],
    }
    if not manifest_path.is_file():
        result["errors"].append(f"Missing frozen manifest: {manifest_path}")
        return result

    all_ok = True
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            all_ok = False
            result["errors"].append(f"Malformed manifest line: {line}")
            continue
        expected_hash, rel_path = parts[0].strip(), parts[1].strip().lstrip("*")
        target = repo_root / rel_path
        if not target.is_file():
            all_ok = False
            result["entries"].append({
                "path": rel_path, "expected": expected_hash, "actual": None, "status": "MISSING",
            })
            result["errors"].append(f"Missing frozen file: {rel_path}")
            continue
        actual_hash = sha256_file(target)
        ok = actual_hash == expected_hash
        if not ok:
            all_ok = False
            result["errors"].append(f"Hash mismatch for {rel_path}: expected {expected_hash}, got {actual_hash}")
        result["entries"].append({
            "path": rel_path,
            "expected": expected_hash,
            "actual": actual_hash,
            "status": "OK" if ok else "MISMATCH",
        })
    result["passed"] = all_ok and len(result["entries"]) > 0
    return result


def collect_git_info(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    branch = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root)
    commit = _run_cmd(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root)
    status = _run_cmd(["git", "status", "--short"], cwd=repo_root)
    return {
        "repo_root": str(repo_root),
        "branch": branch["stdout"] if branch["ok"] else None,
        "commit": commit["stdout"] if commit["ok"] else None,
        "dirty_lines": status["stdout"].splitlines() if status["ok"] and status["stdout"] else [],
    }


def collect_gpu_and_vulkan_info() -> Dict[str, Any]:
    nvidia = _run_cmd([
        "nvidia-smi",
        "--query-gpu=index,name,driver_version,memory.total,compute_cap",
        "--format=csv,noheader",
    ])
    gpus: List[Dict[str, str]] = []
    if nvidia["ok"] and nvidia["stdout"]:
        for line in nvidia["stdout"].splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) >= 5:
                gpus.append({
                    "index": cols[0],
                    "name": cols[1],
                    "driver_version": cols[2],
                    "memory_total": cols[3],
                    "compute_cap": cols[4],
                })
            elif line:
                gpus.append({"raw": line})

    vk_icd = os.environ.get("VK_ICD_FILENAMES", "")
    vulkan = _run_cmd(["vulkaninfo", "--summary"])
    vk_devices: List[str] = []
    if vulkan["ok"] and vulkan["stdout"]:
        for line in vulkan["stdout"].splitlines():
            if "deviceName" in line:
                vk_devices.append(line.strip())

    return {
        "nvidia_smi_ok": nvidia["ok"],
        "gpus": gpus,
        "nvidia_smi_error": None if nvidia["ok"] else nvidia["stderr"],
        "vk_icd_filenames": vk_icd or None,
        "vk_icd_readable": bool(vk_icd and os.access(vk_icd, os.R_OK)),
        "vulkaninfo_ok": vulkan["ok"],
        "vulkan_devices": vk_devices,
        "vulkaninfo_error": None if vulkan["ok"] else vulkan["stderr"],
        "display": os.environ.get("DISPLAY") or None,
        "xdg_runtime_dir": os.environ.get("XDG_RUNTIME_DIR") or None,
        "omni_kit_allow_root": os.environ.get("OMNI_KIT_ALLOW_ROOT") or None,
    }


def collect_python_and_packages() -> Dict[str, Any]:
    py_ver = platform.python_version()
    pkgs: Dict[str, Dict[str, Any]] = {}
    for pkg in ("torch", "isaacsim", "isaaclab", "rsl-rl-lib", "numpy", "pytest"):
        try:
            ver = importlib.metadata.version(pkg)
            base = BASELINE_VERSIONS.get(pkg)
            if pkg == "isaaclab":
                release_ver = _detect_isaaclab_release()
                status = classify_isaaclab_version(ver, release_ver)
                pkgs[pkg] = {
                    "installed": True,
                    "version": ver,
                    "dist_version": ver,
                    "release_version": release_ver,
                    "baseline_release": base,
                    "baseline_dist": ISAACLAB_BASELINE_DIST,
                    "baseline": f"release {base} (dist {ISAACLAB_BASELINE_DIST})",
                    "status": status,
                }
            else:
                if base is None:
                    cmp = "present"
                elif _ver_matches(ver, base):
                    cmp = "match"
                else:
                    cmp = "diff"
                pkgs[pkg] = {"installed": True, "version": ver, "baseline": base, "status": cmp}
        except importlib.metadata.PackageNotFoundError:
            entry: Dict[str, Any] = {
                "installed": False,
                "version": None,
                "baseline": BASELINE_VERSIONS.get(pkg),
                "status": "missing",
            }
            if pkg == "isaaclab":
                entry["dist_version"] = None
                entry["release_version"] = None
                entry["baseline_release"] = BASELINE_VERSIONS["isaaclab"]
                entry["baseline_dist"] = ISAACLAB_BASELINE_DIST
                entry["baseline"] = f"release {BASELINE_VERSIONS['isaaclab']} (dist {ISAACLAB_BASELINE_DIST})"
            pkgs[pkg] = entry

    torch_cuda: Dict[str, Any] = {"available": False, "cuda_version": None, "device_count": 0, "devices": []}
    if pkgs["torch"]["installed"]:
        try:
            import torch  # type: ignore

            torch_cuda["cuda_version"] = torch.version.cuda
            torch_cuda["available"] = bool(torch.cuda.is_available())
            if torch_cuda["available"]:
                cnt = torch.cuda.device_count()
                torch_cuda["device_count"] = cnt
                torch_cuda["devices"] = [
                    {
                        "index": i,
                        "name": torch.cuda.get_device_name(i),
                        "capability": list(torch.cuda.get_device_capability(i)),
                    }
                    for i in range(cnt)
                ]
        except Exception as exc:
            torch_cuda["error"] = f"{type(exc).__name__}: {exc}"

    py_status = "match" if _ver_matches(py_ver, BASELINE_VERSIONS["python"]) else "diff"
    return {
        "executable": sys.executable,
        "version": py_ver,
        "baseline": BASELINE_VERSIONS["python"],
        "status": py_status,
        "packages": pkgs,
        "torch_cuda": torch_cuda,
    }


def inspect_usd_asset(explicit_usd: Optional[Path] = None) -> Dict[str, Any]:
    env_usd = os.environ.get("MOTION_RL_G1_USD")
    target_str = str(explicit_usd) if explicit_usd else (env_usd or "")
    info: Dict[str, Any] = {
        "env_MOTION_RL_G1_USD": env_usd or None,
        "checked_path": target_str or None,
        "exists": False,
        "size_bytes": None,
        "sha256": None,
    }
    if target_str:
        p = Path(target_str).expanduser()
        if p.is_file():
            info["exists"] = True
            info["resolved_path"] = str(p.resolve())
            info["size_bytes"] = p.stat().st_size
            info["sha256"] = sha256_file(p)
    return info


def inspect_checkpoint(ckpt_path: Path) -> Dict[str, Any]:
    """Validate checkpoint and sibling config dependencies matching script/gain_run.py::restore_configs.

    Required sibling files (used by restore_configs):
      - params/env.pkl
      - params/agent.json
    Optional human-inspection file:
      - params/env.yaml
    """
    p = ckpt_path.expanduser()
    info: Dict[str, Any] = {
        "input_path": str(ckpt_path),
        "resolved_path": str(p.resolve()) if p.exists() else None,
        "exists": p.is_file(),
        "size_bytes": None,
        "sha256": None,
        "matched_e3a_ref": None,
        "params_dir": None,
        "env_pkl_exists": False,
        "env_pkl_sha256": None,
        "agent_json_exists": False,
        "agent_json_sha256": None,
        "env_yaml_exists": False,
        "env_yaml_sha256": None,
        "agent_summary": {},
        "config_hints": {},
        "missing": [],
    }
    if not p.is_file():
        info["missing"].append(f"checkpoint file not found: {p}")
        return info

    info["size_bytes"] = p.stat().st_size
    digest = sha256_file(p)
    info["sha256"] = digest
    for tag, ref_hash in KNOWN_E3A_CHECKPOINTS.items():
        if digest == ref_hash:
            info["matched_e3a_ref"] = tag
            break

    params_dir = p.resolve().parent / "params"
    info["params_dir"] = str(params_dir)
    env_pkl = params_dir / "env.pkl"
    agent_json = params_dir / "agent.json"
    env_yaml = params_dir / "env.yaml"

    info["env_pkl_exists"] = env_pkl.is_file()
    if info["env_pkl_exists"]:
        info["env_pkl_sha256"] = sha256_file(env_pkl)
    else:
        info["missing"].append(f"missing required sibling config: {env_pkl}")

    info["agent_json_exists"] = agent_json.is_file()
    if info["agent_json_exists"]:
        info["agent_json_sha256"] = sha256_file(agent_json)
        try:
            agent_cfg = json.loads(agent_json.read_text(encoding="utf-8"))
            if isinstance(agent_cfg, dict):
                summary: Dict[str, Any] = {}
                for k in ("seed", "max_iterations", "clip_actions", "experiment_name", "run_name"):
                    if k in agent_cfg:
                        summary[k] = agent_cfg[k]
                info["agent_summary"] = summary
            else:
                info["missing"].append(f"invalid agent.json (expected JSON object): {agent_json}")
        except Exception as exc:
            info["missing"].append(f"unreadable agent.json ({type(exc).__name__}: {exc}): {agent_json}")
    else:
        info["missing"].append(f"missing required sibling config: {agent_json}")

    # Optional env.yaml (human-readable dump; never blocks replay)
    info["env_yaml_exists"] = env_yaml.is_file()
    if info["env_yaml_exists"]:
        info["env_yaml_sha256"] = sha256_file(env_yaml)
        text = env_yaml.read_text(encoding="utf-8", errors="replace")
        hints: Dict[str, str] = {}
        for line in text.splitlines():
            s = line.strip()
            for key in ("dt:", "decimation:", "usd_path:", "episode_length_s:"):
                if s.startswith(key) and key[:-1] not in hints:
                    hints[key[:-1]] = s[len(key):].strip()
        info["config_hints"] = hints
    return info


def inspect_e3a_reference(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    ref_root = repo_root / E3A_REF_ROOT_REL
    out: Dict[str, Any] = {
        "root": str(ref_root),
        "exists": ref_root.is_dir(),
        "datasets": {},
    }
    if not ref_root.is_dir():
        return out
    for name in ("exp09_m699", "exp10_m399"):
        d = ref_root / name
        if not d.is_dir():
            out["datasets"][name] = {"exists": False}
            continue
        speeds_found = []
        for spd in ("0.5", "1", "2"):
            if (d / f"steady_{spd}.npz").is_file() and (d / f"steady_{spd}_meta.json").is_file():
                speeds_found.append(spd)
        out["datasets"][name] = {
            "exists": True,
            "manifest_exists": (d / "manifest.json").is_file(),
            "speeds_present": speeds_found,
        }
    return out


def run_preflight(
    checkpoints: Sequence[Path],
    usd_path: Optional[Path] = None,
    run_isaac_preflight: bool = False,
    device: str = "cuda:0",
    preflight_num_envs: int = 1,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    frozen = verify_frozen_manifest(repo_root)
    git_info = collect_git_info(repo_root)
    gpu_vk = collect_gpu_and_vulkan_info()
    py_info = collect_python_and_packages()
    usd_info = inspect_usd_asset(usd_path)
    ckpt_infos = [inspect_checkpoint(c) for c in checkpoints]
    e3a_ref = inspect_e3a_reference(repo_root)

    missing_items: List[str] = []
    warnings: List[str] = []

    if not frozen["passed"]:
        missing_items.append("Mud Model V1.0 frozen manifest verification failed")
    if not gpu_vk["nvidia_smi_ok"] or not gpu_vk["gpus"]:
        missing_items.append("No NVIDIA GPU detected via nvidia-smi")
    if not gpu_vk["vulkaninfo_ok"] or not gpu_vk["vulkan_devices"]:
        missing_items.append("Vulkan device not exposed (check vulkaninfo / VK_ICD_FILENAMES)")
    for pkg in ("torch", "isaacsim", "isaaclab", "rsl-rl-lib"):
        pinfo = py_info["packages"][pkg]
        if not pinfo["installed"]:
            missing_items.append(f"Python package missing: {pkg}")
        elif pinfo["status"] == "diff":
            warnings.append(
                f"Version diff for {pkg}: installed={pinfo['version']}, baseline={pinfo['baseline']}"
            )
    if py_info["packages"]["torch"]["installed"] and not py_info["torch_cuda"]["available"]:
        missing_items.append("torch.cuda.is_available() is False")
    if not usd_info["exists"]:
        missing_items.append(
            "G1 USD asset not found (set MOTION_RL_G1_USD or pass --usd-path)"
        )
    for ci in ckpt_infos:
        missing_items.extend(ci["missing"])
        if ci["exists"] and ci["matched_e3a_ref"] is None:
            warnings.append(
                f"Checkpoint {ci['input_path']} sha256={ci['sha256']} does not match E3a exp09_m699/exp10_m399"
            )
    if not e3a_ref["exists"]:
        warnings.append(f"E3a reference directory missing: {e3a_ref['root']}")

    isaac_preflight_res: Optional[Dict[str, Any]] = None
    if run_isaac_preflight:
        cmd = [
            "bash",
            str(repo_root / G1_BASELINE_SCRIPT_REL),
            "train",
            "--preflight",
            "--num_envs",
            str(preflight_num_envs),
            "--device",
            device,
        ]
        isaac_preflight_res = _run_cmd(cmd, cwd=repo_root, timeout=600)
        isaac_preflight_res["command"] = cmd
        if not isaac_preflight_res["ok"]:
            missing_items.append("Isaac G1 baseline --preflight failed")

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "preflight",
        "git": git_info,
        "frozen_mud_v1": frozen,
        "gpu_vulkan": gpu_vk,
        "python": py_info,
        "usd_asset": usd_info,
        "checkpoints": ckpt_infos,
        "e3a_reference": e3a_ref,
        "isaac_preflight": isaac_preflight_res,
        "missing_items": missing_items,
        "warnings": warnings,
        "ready_for_server_replay": len(missing_items) == 0,
    }
    return report


def validate_output_dir_safety(
    output_dir: Path,
    allow_overwrite: bool = False,
    repo_root: Path = REPO_ROOT,
) -> Path:
    resolved = output_dir.expanduser().resolve()
    e3a_root = (repo_root / E3A_REF_ROOT_REL).resolve()
    try:
        resolved.relative_to(e3a_root)
        raise ValueError(
            f"Refusing to write inside protected E3a reference directory: {resolved}"
        )
    except ValueError as exc:
        if "Refusing to write" in str(exc):
            raise

    if resolved.exists():
        if not resolved.is_dir():
            raise ValueError(f"Output path exists and is not a directory: {resolved}")
        existing = list(resolved.iterdir())
        if existing and not allow_overwrite:
            raise FileExistsError(
                f"Output directory is non-empty ({len(existing)} entries): {resolved}. "
                "Use a fresh --output-dir to protect existing data (or pass --allow-overwrite explicitly)."
            )
    return resolved


def build_collect_command(
    checkpoint: Path,
    output_dir: Path,
    speeds: Sequence[float],
    num_envs: int,
    duration: float,
    seed: int,
    device: str,
    gui: bool = False,
    repo_root: Path = REPO_ROOT,
) -> List[str]:
    cmd = [
        "bash",
        str(repo_root / COLLECT_SCRIPT_REL),
        "--checkpoint",
        str(checkpoint.expanduser().resolve()),
        "--output-dir",
        str(output_dir.expanduser().resolve()),
        "--speeds",
        *[f"{float(s):g}" for s in speeds],
        "--num-envs",
        str(int(num_envs)),
        "--duration",
        f"{float(duration):g}",
        "--seed",
        str(int(seed)),
        "--device",
        str(device),
    ]
    if gui:
        cmd.append("--gui")
    return cmd


def validate_replay_manifest(
    manifest: Dict[str, Any],
    expected_speeds: Sequence[float],
) -> Tuple[bool, List[str]]:
    """Verify replay manifest has non-empty scenarios covering all expected speeds and passing validation."""
    errors: List[str] = []
    scenarios = manifest.get("scenarios")
    if not isinstance(scenarios, list) or len(scenarios) == 0:
        errors.append("manifest.json has empty or missing 'scenarios' list")
        return False, errors

    by_tag: Dict[str, Dict[str, Any]] = {}
    for s in scenarios:
        if isinstance(s, dict) and "tag" in s:
            by_tag[str(s["tag"])] = s

    expected_tags = [f"steady_{float(v):g}" for v in expected_speeds]
    for tag in expected_tags:
        if tag not in by_tag:
            errors.append(f"Expected scenario tag missing from manifest: {tag}")
            continue
        entry = by_tag[tag]
        if entry.get("validation_passed") is not True:
            errors.append(f"Scenario validation did not pass: {tag}")
        for fkey in ("npz", "meta"):
            fpath = entry.get(fkey)
            if not fpath or not Path(fpath).is_file():
                errors.append(f"Scenario {tag} missing output file ({fkey}): {fpath}")

    return len(errors) == 0, errors


def compare_replay_dirs(
    cand_dir: Path,
    ref_dir: Path,
    speeds: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    import numpy as np

    cand_dir = cand_dir.expanduser().resolve()
    ref_dir = ref_dir.expanduser().resolve()
    if speeds is None:
        tags = sorted(p.stem for p in cand_dir.glob("steady_*.npz"))
    else:
        tags = [f"steady_{float(s):g}" for s in speeds]

    comparisons: List[Dict[str, Any]] = []
    compared_count = 0
    missing_count = 0

    for tag in tags:
        c_npz = cand_dir / f"{tag}.npz"
        c_meta_p = cand_dir / f"{tag}_meta.json"
        r_npz = ref_dir / f"{tag}.npz"
        r_meta_p = ref_dir / f"{tag}_meta.json"
        entry: Dict[str, Any] = {"tag": tag, "compared": False}
        missing = [str(p) for p in (c_npz, c_meta_p, r_npz, r_meta_p) if not p.is_file()]
        if missing:
            missing_count += 1
            entry["missing_files"] = missing
            comparisons.append(entry)
            continue

        c_meta = json.loads(c_meta_p.read_text(encoding="utf-8"))
        r_meta = json.loads(r_meta_p.read_text(encoding="utf-8"))
        c_data = np.load(c_npz)
        r_data = np.load(r_npz)

        t_min = min(int(c_data["time_s"].shape[0]), int(r_data["time_s"].shape[0]))
        e_min = min(int(c_data["valid"].shape[1]), int(r_data["valid"].shape[1]))

        def _max_abs_first(key: str) -> Optional[float]:
            if key not in c_data or key not in r_data:
                return None
            a = np.asarray(c_data[key][0, :e_min], dtype=np.float64)
            b = np.asarray(r_data[key][0, :e_min], dtype=np.float64)
            return float(np.max(np.abs(a - b)))

        def _body_forward_vx(data: Any) -> np.ndarray:
            """Rotate world linear velocity into body frame using IsaacLab wxyz quaternion."""
            q = np.asarray(data["root_quat_wxyz"], dtype=np.float64)
            qn = np.linalg.norm(q, axis=-1, keepdims=True)
            q = q / np.maximum(qn, 1e-12)
            w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
            # First column of R(q) is body +x axis in world frame: (R^T v_w)_x = dot(R[:, 0], v_w)
            r00 = 1.0 - 2.0 * (y * y + z * z)
            r10 = 2.0 * (x * y + z * w)
            r20 = 2.0 * (x * z - y * w)
            vw = np.asarray(data["root_lin_vel_w"], dtype=np.float64)
            return r00 * vw[..., 0] + r10 * vw[..., 1] + r20 * vw[..., 2]

        def _speed_rmse(data: Any, cmd_v: float) -> float:
            valid = data["valid"].astype(bool)
            vx_b = _body_forward_vx(data)
            if not np.any(valid):
                return float("nan")
            return float(np.sqrt(np.mean((vx_b[valid] - cmd_v) ** 2)))

        spd_cmd = float(c_meta.get("speed_cmd_mps", r_meta.get("speed_cmd_mps", 0.0)))
        c_valid = c_data["valid"].astype(bool)
        r_valid = r_data["valid"].astype(bool)
        c_fz = np.asarray(c_data["foot_forces_w"][:, :, :, 2], dtype=np.float64)
        r_fz = np.asarray(r_data["foot_forces_w"][:, :, :, 2], dtype=np.float64)
        c_rmse = round(_speed_rmse(c_data, spd_cmd), 6)
        r_rmse = round(_speed_rmse(r_data, spd_cmd), 6)

        compared_count += 1
        entry.update({
            "compared": True,
            "shape_candidate": {"T": int(c_data["time_s"].shape[0]), "E": int(c_data["valid"].shape[1])},
            "shape_reference": {"T": int(r_data["time_s"].shape[0]), "E": int(r_data["valid"].shape[1])},
            "compared_overlap": {"T": t_min, "E": e_min},
            "meta_checks": {
                "checkpoint_sha256_match": c_meta.get("checkpoint_sha256") == r_meta.get("checkpoint_sha256"),
                "physics_dt_match": c_meta.get("physics_dt_s") == r_meta.get("physics_dt_s"),
                "step_dt_match": c_meta.get("step_dt_s") == r_meta.get("step_dt_s"),
                "total_mass_diff_kg": round(
                    float(c_meta.get("total_mass_kg_env0", 0.0)) - float(r_meta.get("total_mass_kg_env0", 0.0)),
                    6,
                ),
                "completed_envs_candidate": c_meta.get("completed_envs"),
                "completed_envs_reference": r_meta.get("completed_envs"),
            },
            "first_substep_max_abs_diff": {
                "root_pos_w_m": _max_abs_first("root_pos_w"),
                "foot_pos_w_m": _max_abs_first("foot_pos_w"),
                "joint_pos_rad": _max_abs_first("joint_pos"),
                "action": _max_abs_first("action"),
            },
            "summary_metrics": {
                "speed_rmse_definition": "body-frame forward vx_b = (R(root_quat_wxyz)^T @ root_lin_vel_w)_x over all valid physics substeps",
                "valid_physics_substeps_candidate": int(np.sum(c_valid)),
                "valid_physics_substeps_reference": int(np.sum(r_valid)),
                "speed_rmse_candidate_mps": c_rmse,
                "speed_rmse_reference_mps": r_rmse,
                "max_foot_fz_candidate_N": round(float(np.max(c_fz[c_valid])) if np.any(c_valid) else 0.0, 3),
                "max_foot_fz_reference_N": round(float(np.max(r_fz[r_valid])) if np.any(r_valid) else 0.0, 3),
            },
        })
        comparisons.append(entry)

    comparable = len(tags) > 0 and missing_count == 0 and compared_count == len(tags)
    if len(tags) == 0:
        reason = f"No steady_*.npz files found to compare in {cand_dir}"
    elif missing_count > 0:
        reason = f"Missing comparison files for {missing_count}/{len(tags)} scenario(s)"
    else:
        reason = "OK"

    return {
        "candidate_dir": str(cand_dir),
        "reference_dir": str(ref_dir),
        "comparable": comparable,
        "reason": reason,
        "requested_count": len(tags),
        "compared_count": compared_count,
        "missing_count": missing_count,
        "comparisons": comparisons,
    }


def print_preflight_summary(report: Dict[str, Any]) -> None:
    print("=== G1 Mud M0 Preflight Report ===", flush=True)
    git = report["git"]
    print(f"Repo: {git['repo_root']} (branch={git['branch']}, commit={git['commit']})", flush=True)
    frozen = report["frozen_mud_v1"]
    print(f"Mud Model V1.0 sha256: {'PASS' if frozen['passed'] else 'FAIL'} ({len(frozen['entries'])} files)", flush=True)
    gpu_vk = report["gpu_vulkan"]
    if gpu_vk["gpus"]:
        for g in gpu_vk["gpus"]:
            print(f"GPU: {g}", flush=True)
    else:
        print(f"GPU: unavailable ({gpu_vk['nvidia_smi_error']})", flush=True)
    print(f"Vulkan ICD: {gpu_vk['vk_icd_filenames']} (readable={gpu_vk['vk_icd_readable']}), devices={gpu_vk['vulkan_devices']}", flush=True)
    py = report["python"]
    print(f"Python: {py['version']} (baseline {py['baseline']}, status={py['status']}) @ {py['executable']}", flush=True)
    for name, info in py["packages"].items():
        if name == "isaaclab":
            print(
                f"  {name}: dist={info['dist_version']} release={info['release_version']} "
                f"(baseline={info['baseline']}, status={info['status']})",
                flush=True,
            )
        else:
            print(f"  {name}: {info['version']} (baseline={info['baseline']}, status={info['status']})", flush=True)
    print(f"Torch CUDA: available={py['torch_cuda']['available']}, cuda={py['torch_cuda']['cuda_version']}, devices={py['torch_cuda']['devices']}", flush=True)
    usd = report["usd_asset"]
    print(f"G1 USD: path={usd['checked_path']}, exists={usd['exists']}, sha256={usd['sha256']}", flush=True)
    for ci in report["checkpoints"]:
        print(
            f"Checkpoint: {ci['input_path']} exists={ci['exists']} sha256={ci['sha256']} "
            f"e3a_ref={ci['matched_e3a_ref']} env_pkl={ci['env_pkl_exists']} "
            f"agent_json={ci['agent_json_exists']} env_yaml={ci['env_yaml_exists']}",
            flush=True,
        )
    if report["warnings"]:
        print("Warnings:", flush=True)
        for w in report["warnings"]:
            print(f"  - {w}", flush=True)
    if report["missing_items"]:
        print("Diagnostic missing/failed items:", flush=True)
        for m in report["missing_items"]:
            print(f"  - {m}", flush=True)
    print(f"Ready for server replay: {report['ready_for_server_replay']}", flush=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("preflight", "replay", "compare"),
        default="preflight",
        help="Operation mode: preflight (default), replay (rigid G1 collection), or compare (vs E3a reference).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        default=[],
        help="Explicit path to G1 .pt checkpoint (may be repeated in preflight mode; single path in replay mode).",
    )
    parser.add_argument("--usd-path", type=Path, default=None, help="Optional explicit G1 USD asset path.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for replay mode (must be new/empty).")
    parser.add_argument("--ref-dir", type=Path, default=None, help="Reference E3a directory for comparison.")
    parser.add_argument("--cand-dir", type=Path, default=None, help="Candidate replay directory for compare mode.")
    parser.add_argument(
        "--stage",
        choices=tuple(STAGE_PRESETS.keys()),
        default=None,
        help="Replay stage preset: single (1 env 8s 1.0m/s), baseline4 (4 envs 8s 1.0m/s), full4 (4 envs 8s 0.5/1.0/2.0m/s).",
    )
    parser.add_argument("--speeds", type=float, nargs="+", default=None, help="Forward speeds in m/s.")
    parser.add_argument("--num-envs", type=int, default=None, help="Parallel environments per speed.")
    parser.add_argument("--duration", type=float, default=None, help="Replay duration in seconds.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default 42).")
    parser.add_argument("--device", default="cuda:0", help="Simulator and policy device (default cuda:0).")
    parser.add_argument("--gui", action="store_true", help="Run replay with GUI (default headless).")
    parser.add_argument("--isaac-preflight", action="store_true", help="Also run script/g1_baseline.sh train --preflight.")
    parser.add_argument("--preflight-num-envs", type=int, default=1, help="num_envs for --isaac-preflight (default 1).")
    parser.add_argument("--allow-overwrite", action="store_true", help="Allow writing into an existing non-empty output-dir.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print replay command without launching Isaac.")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero in preflight mode if any missing_items exist.")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional path to save JSON report.")
    return parser.parse_args(argv)


def _save_json(path: Path, payload: Dict[str, Any]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.mode == "preflight":
        report = run_preflight(
            checkpoints=args.checkpoint,
            usd_path=args.usd_path,
            run_isaac_preflight=args.isaac_preflight,
            device=args.device,
            preflight_num_envs=args.preflight_num_envs,
        )
        print_preflight_summary(report)
        if args.report_json:
            _save_json(args.report_json, report)
            print(f"Saved preflight report -> {args.report_json.expanduser().resolve()}", flush=True)
        if not report["frozen_mud_v1"]["passed"]:
            return 2
        if args.strict and not report["ready_for_server_replay"]:
            return 1
        return 0

    if args.mode == "compare":
        if not args.cand_dir or not args.ref_dir:
            raise ValueError("--mode compare requires both --cand-dir and --ref-dir")
        cmp_report = compare_replay_dirs(args.cand_dir, args.ref_dir, speeds=args.speeds)
        print(json.dumps(cmp_report, indent=2, ensure_ascii=False), flush=True)
        if args.report_json:
            _save_json(args.report_json, cmp_report)
        return 0 if cmp_report["comparable"] else 1

    # mode == "replay"
    if len(args.checkpoint) != 1:
        raise ValueError("--mode replay requires exactly one --checkpoint path")
    if args.output_dir is None:
        raise ValueError("--mode replay requires an explicit --output-dir")

    ckpt = args.checkpoint[0]
    preset = STAGE_PRESETS[args.stage] if args.stage else {"num_envs": 1, "duration": 8.0, "speeds": [1.0], "seed": 42}
    speeds = args.speeds if args.speeds is not None else list(preset["speeds"])
    num_envs = args.num_envs if args.num_envs is not None else int(preset["num_envs"])
    duration = args.duration if args.duration is not None else float(preset["duration"])
    seed = args.seed if args.seed is not None else int(preset["seed"])

    if num_envs < 1 or duration <= 0.0:
        raise ValueError("num_envs must be >= 1 and duration > 0")

    out_dir = validate_output_dir_safety(args.output_dir, allow_overwrite=args.allow_overwrite)

    # Always run preflight checks first (without failing on dry-run GPU absence)
    pre = run_preflight(
        checkpoints=[ckpt],
        usd_path=args.usd_path,
        run_isaac_preflight=False,
        device=args.device,
    )
    print_preflight_summary(pre)
    if not pre["frozen_mud_v1"]["passed"]:
        print("ERROR: Frozen Mud Model V1.0 sha256 check failed; aborting replay.", file=sys.stderr, flush=True)
        return 2
    if not pre["checkpoints"][0]["exists"] or pre["checkpoints"][0]["missing"]:
        print(f"ERROR: Checkpoint validation failed: {pre['checkpoints'][0]['missing']}", file=sys.stderr, flush=True)
        return 2

    cmd = build_collect_command(
        checkpoint=ckpt,
        output_dir=out_dir,
        speeds=speeds,
        num_envs=num_envs,
        duration=duration,
        seed=seed,
        device=args.device,
        gui=args.gui,
    )
    print(f"Replay command: {' '.join(cmd)}", flush=True)
    if args.dry_run:
        if args.report_json:
            _save_json(args.report_json, {"preflight": pre, "dry_run": True, "command": cmd})
        return 0

    if not pre["ready_for_server_replay"]:
        print("ERROR: Server preflight not ready; aborting replay.", file=sys.stderr, flush=True)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    _save_json(out_dir / "m0_preflight.json", pre)
    env = os.environ.copy()
    if args.usd_path is not None:
        env["MOTION_RL_G1_USD"] = str(args.usd_path.expanduser().resolve())

    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False)
    if proc.returncode != 0:
        return proc.returncode

    # Verify manifest and validation files produced by collect_g1_loads.py
    manifest_p = out_dir / "manifest.json"
    if not manifest_p.is_file():
        print(f"ERROR: Missing manifest after collection: {manifest_p}", file=sys.stderr, flush=True)
        return 1
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    manifest_ok, manifest_errors = validate_replay_manifest(manifest, speeds)
    if not manifest_ok:
        print(f"ERROR: Manifest validation failed: {manifest_errors}", file=sys.stderr, flush=True)
        return 1

    cmp_report = None
    if args.ref_dir is not None:
        cmp_report = compare_replay_dirs(out_dir, args.ref_dir, speeds=speeds)
        _save_json(out_dir / "m0_comparison.json", cmp_report)
        print(f"Saved E3a comparison -> {out_dir / 'm0_comparison.json'}", flush=True)
        if not cmp_report["comparable"]:
            print(f"ERROR: Explicit --ref-dir comparison incomplete: {cmp_report['reason']}", file=sys.stderr, flush=True)
            return 1

    # Re-verify frozen manifest after replay
    post_frozen = verify_frozen_manifest()
    if not post_frozen["passed"]:
        print("ERROR: Post-replay Mud Model V1.0 sha256 check failed!", file=sys.stderr, flush=True)
        return 2

    if args.report_json:
        _save_json(args.report_json, {
            "preflight": pre,
            "command": cmd,
            "manifest": manifest,
            "comparison": cmp_report,
            "post_frozen_passed": post_frozen["passed"],
        })
    return 0


if __name__ == "__main__":
    sys.exit(main())
