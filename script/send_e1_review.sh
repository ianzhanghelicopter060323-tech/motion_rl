#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
exec python3 - "$@" <<'PY'
import json
from pathlib import Path
import subprocess
import sys

task = "motion-rl-e1-r1-20261223-162942-bcc348"
prev = "arm-trajec-ros-docs-20261222-170425-d5fdb8"
base = Path("/home/ian/whisper_ws/handoff")
src = Path("docs/patent/muddy_walk/1-env_model") / f"plan_{task}.md"
dst = base / "docs" / src.name

def check(state, history):
    a, c = state.get("agy") or {}, state.get("codex") or {}
    if any(x.get("task_id") == task for x in [a, c, *history]):
        return "duplicate"
    if (a.get("task_id"), a.get("type"), a.get("status")) != (prev, "ros_finish", "pass"):
        return "conflict"
    if (c.get("task_id"), c.get("type"), c.get("status")) != (prev, "ros_finish_ack", "done"):
        return "conflict"
    return "ready"

def call(*args):
    return json.loads(subprocess.check_output([str(base / "agent-handoff"), *args, "--json"]))

def preflight():
    history = call("history", "-n", "20")
    result = check(call("status"), history)
    if result == "duplicate":
        print("本轮已经交接，不重复发送。")
        sys.exit(0)
    if result != "ready":
        sys.exit("收件箱与上次确认的结束状态不符，未覆盖。")

data = src.read_bytes()
if task not in data.decode("utf-8"):
    sys.exit("送审稿编号不符。")
if sys.argv[1:] == ["--self-test"]:
    state = dict(agy=dict(task_id=prev, type="ros_finish", status="pass"),
                 codex=dict(task_id=prev, type="ros_finish_ack", status="done"))
    assert check(state, []) == "ready"
    assert check(state, [dict(task_id=task)]) == "duplicate"
    assert check(dict(state, agy=dict(task_id=task)), []) == "duplicate"
    assert check(dict(state, agy=dict(task_id="other")), []) == "conflict"
    assert check({}, []) == "conflict"
    print("5 checks passed")
    sys.exit(0)
if sys.argv[1:]:
    sys.exit("Usage: bash script/send_e1_review.sh [--self-test]")
preflight()
try:
    with dst.open("xb") as f:
        f.write(data)
except FileExistsError:
    pass
if dst.read_bytes() != data:
    sys.exit("已有不同版本的送审稿，未覆盖。")
preflight()
reply = call("send", "--to", "agy", "--task-id", task, "--doc", str(dst),
             "--summary", "E1 第一轮数学审核",
             "--prompt", "请独立核查 Chen 2026 参数、离散化和接触事件，按第六节同 ID 回报。只审数学，不改代码。")
msg = reply["payload"]
if not reply.get("saved") or msg.get("task_id") != task or msg.get("doc_path") != str(dst):
    sys.exit("发送结果异常，请查历史，勿重复发送。")
print(json.dumps(reply, ensure_ascii=False, indent=2))
PY
