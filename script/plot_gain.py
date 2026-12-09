"""Plot measured speed, adaptive gains and torque from an evaluation trace CSV."""

import argparse
import csv
from pathlib import Path


def plot(trace, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with trace.open(newline="") as data:
        rows = list(csv.DictReader(data))
    if not rows:
        raise ValueError(f"No samples in {trace}")
    time = [float(row["time_s"]) for row in rows]
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(9, 8), constrained_layout=True)
    panels = (
        ("Forward speed (m/s)", (("vx", "Measured"), ("command_x", "Command"))),
        ("Kp (N·m/rad)", (("kp", "Kp"),)),
        ("Kd (N·m·s/rad)", (("kd", "Kd"),)),
        ("Torque (N·m)", (("requested_torque", "Requested"), ("applied_torque", "Applied"))),
    )
    for ax, (ylabel, series) in zip(axes, panels):
        for i, (key, label) in enumerate(series):
            ax.plot(time, [float(row[key]) for row in rows], label=label,
                    linestyle="--" if i else "-", marker="." if len(time) == 1 else None)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        if len(series) > 1:
            ax.legend(loc="best")
    axes[-1].set_xlabel("Time from reset (s)")
    end = "fall" if int(rows[-1]["fell"]) else "completed"
    fig.suptitle(f"Go2  ·  {rows[0]['joint']}  ·  environment {rows[0]['env_id']}  ·  {end}")
    fig.savefig(output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="joint_trace.csv from evaluate_gain.py")
    parser.add_argument("--output", type=Path, help="Plot path (default: joint_trace.png beside the CSV).")
    args = parser.parse_args()
    plot(args.trace, args.output or args.trace.with_suffix(".png"))
