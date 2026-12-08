"""Wait for the Isaac Lab installer and notify the bound AutoDL WeChat account."""

import argparse
import getpass
import json
import os
from pathlib import Path
import select
import subprocess
import time
from urllib import error, request


ENDPOINT = "https://www.autodl.com/api/v1/wechat/message/send"
TOKEN_FILE = Path.home() / ".config" / "motion_rl" / "autodl-wechat-token"
ENV_PYTHON = Path("/root/autodl-tmp/motion_rl/env/bin/python")


def configure():
    token = getpass.getpass("AutoDL developer token: ").strip()
    if not token:
        raise SystemExit("No token entered.")
    TOKEN_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(token + "\n")
    print("Token saved.", flush=True)


def process_state(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0], fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def wait_for_exit(pid):
    state = process_state(pid)
    if state is None:
        return
    if b"isaaclab.sh" not in Path(f"/proc/{pid}/cmdline").read_bytes():
        raise SystemExit(f"PID {pid} is not the Isaac Lab installer.")
    if hasattr(os, "pidfd_open"):
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            return
        except OSError:
            fd = None
        if fd is not None:
            try:
                if process_state(pid) == state:
                    poller = select.poll()
                    poller.register(fd, select.POLLIN)
                    poller.poll()
                    return
            finally:
                os.close(fd)
    while (current := process_state(pid)) and current[0] != "Z" and current[1] == state[1]:
        time.sleep(20)


def check_installation():
    result = subprocess.run(
        [str(ENV_PYTHON), "-m", "pip", "show",
         "isaaclab", "isaaclab_tasks", "isaaclab_rl", "isaaclab_mimic", "rsl-rl-lib", "torch"],
        capture_output=True, text=True, timeout=60,
    )
    versions = [line for line in result.stdout.splitlines()
                if line.startswith(("Name:", "Version:"))]
    print("\n".join(versions), flush=True)
    if result.returncode:
        print(result.stderr.strip(), flush=True)
        return "安装进程已退出，关键包检查未通过，请查看终端。"
    dependencies = subprocess.run(
        [str(ENV_PYTHON), "-m", "pip", "check"],
        capture_output=True, text=True, timeout=60,
    )
    print((dependencies.stdout + dependencies.stderr).strip(), flush=True)
    if dependencies.returncode:
        return "关键包已安装，pip check 仍有问题，请查看日志。"
    return "关键包已安装且依赖检查通过。Go2 仿真还待验证。"


def notify(content):
    print("Waiting for the AutoDL WeChat token if needed.", flush=True)
    while True:
        try:
            token = TOKEN_FILE.read_text().strip()
        except FileNotFoundError:
            token = ""
        if token:
            break
        time.sleep(20)

    payload = json.dumps({
        "title": "Isaac Lab 安装状态",
        "name": "Go2 实验",
        "content": content,
    }).encode()
    req = request.Request(ENDPOINT, data=payload, method="POST", headers={
        "Authorization": token,
        "Content-Type": "application/json",
    })
    try:
        with request.urlopen(req, timeout=20) as response:
            print(f"AutoDL HTTP {response.status}: {response.read(1000).decode()}", flush=True)
    except error.HTTPError as exc:
        raise SystemExit(f"AutoDL rejected the request: HTTP {exc.code}") from None
    except error.URLError as exc:
        raise SystemExit(f"AutoDL request failed: {exc.reason}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--configure", action="store_true")
    modes.add_argument("--pid", type=int)
    modes.add_argument("--check-and-notify", action="store_true")
    args = parser.parse_args()
    if args.configure:
        configure()
        return
    if args.pid:
        print(f"Waiting for installer PID {args.pid}.", flush=True)
        wait_for_exit(args.pid)
    try:
        result = check_installation()
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"Environment check error: {exc}", flush=True)
        result = "安装进程已退出，环境检查无法完成，请查看日志。"
    print(result, flush=True)
    notify(result)


if __name__ == "__main__":
    main()

