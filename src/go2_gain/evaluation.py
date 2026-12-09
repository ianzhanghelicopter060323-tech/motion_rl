"""First-episode statistics for a vectorized constant-speed evaluation."""

import numpy as np


def compare_with_go1_nc(summaries):
    """Compare Go2 measurements with the Go1 NC values in GainAdaptor Table IV."""
    metrics = ("speed_rmse_m_s", "mean_abs_torque_nm", "mean_joint_power_w")
    published = {1.0: (0.1677, 2.8549, 4.9225), 2.0: (0.2223, 3.8447, 11.7928)}
    rows = []
    for summary in summaries:
        speed = summary["command_m_s"]
        reference = published.get(speed, (None, None, None))
        for metric, nc in zip(metrics, reference):
            observed = summary[metric]
            rows.append({
                "command_m_s": speed, "metric": metric, "go2": observed, "go1_nc": nc,
                "go2_minus_go1_nc": observed - nc if nc is not None else None,
            })
    return rows


class FirstEpisodes:
    def __init__(self, num_envs, horizon, dt, command):
        self.horizon = horizon
        self.dt = dt
        self.command = command
        self.active = np.ones(num_envs, dtype=bool)
        self.fell = np.zeros(num_envs, dtype=bool)
        self.steps = np.zeros(num_envs, dtype=np.int64)
        self.squared_error = np.zeros(num_envs)
        self.torque = np.zeros(num_envs)
        self.power = np.zeros(num_envs)

    def update(self, vx, command, mean_abs_torque, mean_joint_power, terminated, timed_out):
        """Consume the pre-reset telemetry, including samples on a terminal step."""
        active = self.active.copy()
        for values in (vx, command, mean_abs_torque, mean_joint_power):
            if values.shape != active.shape or not np.isfinite(values[active]).all():
                raise ValueError("Invalid shape or non-finite evaluation telemetry.")
        if not np.allclose(command[active], self.command, atol=1e-6, rtol=0):
            raise ValueError(f"Simulator did not apply the requested {self.command} m/s command.")
        self.steps[active] += 1
        self.squared_error[active] += (vx[active] - command[active]) ** 2
        self.torque[active] += mean_abs_torque[active]
        self.power[active] += mean_joint_power[active]
        self.fell |= active & terminated
        if np.any(active & timed_out & ~terminated & (self.steps < self.horizon)):
            raise ValueError("Environment timed out before the prescribed evaluation horizon.")
        self.active &= ~(terminated | timed_out | (self.steps >= self.horizon))

    def _statistics(self, index):
        steps = int(self.steps[index].sum())
        return {
            "steps": steps,
            "speed_rmse_m_s": float(np.sqrt(self.squared_error[index].sum() / steps)),
            "mean_abs_torque_nm": float(self.torque[index].sum() / steps),
            "mean_joint_power_w": float(self.power[index].sum() / steps),
        }

    def results(self):
        if self.active.any():
            raise RuntimeError("Evaluation stopped before all first episodes finished.")
        episodes = [
            {"env_id": i, "fell": bool(fell), "duration_s": float(self.steps[i] * self.dt), **self._statistics(i)}
            for i, fell in enumerate(self.fell)
        ]
        falls = int(self.fell.sum())
        count = len(episodes)
        summary = {
            "command_m_s": self.command, "num_envs": count, "falls": falls,
            "completed": count - falls, "completion_rate": (count - falls) / count,
            "mean_duration_s": float(self.steps.mean() * self.dt),
            "control_dt_s": self.dt, "effective_horizon_s": self.horizon * self.dt,
            **self._statistics(slice(None)),
        }
        return summary, episodes
