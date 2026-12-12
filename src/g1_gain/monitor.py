"""Training rollout statistics and configurable performance review triggers."""

from dataclasses import asdict, dataclass
from statistics import mean

from .motion import COMMAND_CLASSES


def sample_training_motion(env):
    import torch

    term = env.command_manager.get_term("base_velocity")
    robot = env.scene["robot"].data
    vx_error = robot.root_lin_vel_b[:, 0] - term.command[:, 0]
    yaw_error = robot.root_ang_vel_w[:, 2] - term.command[:, 2]
    # Isaac Lab retains the last episode's term vector until this environment terminates again.
    contact_failure = env.termination_manager.get_term("base_contact") & env.reset_terminated
    done = env.reset_terminated | env.reset_time_outs
    measures = torch.stack((torch.ones_like(vx_error), vx_error.square(), yaw_error.square(),
                            contact_failure, done), dim=1)
    totals = getattr(env, "g1_motion_totals", None)
    if totals is None:
        totals = measures.new_zeros((len(COMMAND_CLASSES), measures.shape[1]))
        env.g1_motion_totals = totals
    totals.index_add_(0, term.category, measures)
    return torch.zeros_like(vx_error)


@dataclass(frozen=True)
class ReviewRules:
    protection_updates: int = 300
    check_interval: int = 50
    trend_updates: int = 150
    bad_windows: int = 3
    min_samples_per_class: int = 128
    min_improvement: float = 0.03
    max_tracking_error: float = 0.45
    stable_contact: float = 0.20
    stable_length_fraction: float = 0.80
    collapse_contact: float = 0.70
    collapse_length_fraction: float = 0.40
    collapse_tracking_delta: float = 0.15

    def __post_init__(self):
        if min(self.protection_updates, self.check_interval, self.trend_updates,
               self.bad_windows, self.min_samples_per_class) < 1:
            raise ValueError("Monitor windows, protection period and sample counts must be positive")
        if not 0 <= self.stable_contact < self.collapse_contact <= 1:
            raise ValueError("Contact thresholds must define a strictly worse collapse range")
        if not 0 <= self.collapse_length_fraction < self.stable_length_fraction <= 1:
            raise ValueError("Episode length thresholds must define a strictly worse collapse range")
        if min(self.min_improvement, self.max_tracking_error, self.collapse_tracking_delta) <= 0:
            raise ValueError("Tracking thresholds must be positive")


class MotionMonitor:
    def __init__(self, rules, state=None):
        self.rules = rules
        self.state = state if state is not None else {
            "rows": [], "checks": [], "stable_error": None, "trigger": None,
            "best_train": None, "best_tracking": None,
        }

    def update(self, row):
        rules = self.rules
        state = self.state
        width = max(rules.trend_updates, rules.check_interval)
        rows = state["rows"] = (state["rows"] + [row])[-width:]
        if row["updates"] % rules.check_interval or len(rows) < rules.check_interval:
            return None, []
        window = rows[-rules.check_interval:]
        categories = averaged_categories(window, rules.min_samples_per_class)
        tracking = mean(categories.values()) if len(categories) == len(COMMAND_CLASSES) else None
        lengths = [r["length_fraction"] for r in window if r["length_fraction"] is not None]
        rewards = [r["reward"] for r in window if r["reward"] is not None]
        contacts = sum(r["contacts"] for r in window)
        episodes = sum(r["episodes"] for r in window)
        contact = contacts / episodes if episodes else None
        length = mean(lengths) if lengths else None
        check = {"updates": row["updates"], "tracking_error": tracking, "contact": contact, "length": length,
                 "class_errors": categories}
        checks = state["checks"] = (state["checks"] + [check])[-(width // rules.check_interval + rules.bad_windows + 2):]
        backups = []
        if rewards and (state["best_train"] is None or mean(rewards) > state["best_train"]):
            state["best_train"] = mean(rewards)
            state["best_train_updates"] = row["updates"]
            backups.append("best_train.pt")
        if tracking is None or contact is None or length is None:
            return None, backups
        stable = contact <= rules.stable_contact and length >= rules.stable_length_fraction
        if stable:
            if state["best_tracking"] is None or tracking < state["best_tracking"]:
                state["best_tracking"] = tracking
                state["best_tracking_updates"] = row["updates"]
                backups.append("best_tracking.pt")
            if tracking <= rules.max_tracking_error:
                state["stable_error"] = min(tracking, state["stable_error"] or tracking)
        recent = checks[-rules.bad_windows:]
        boundary = row["updates"] - rules.trend_updates
        anchor = next((c for c in reversed(checks) if c["updates"] <= boundary), None)
        trend = [anchor, *(c for c in checks if c["updates"] > boundary)] if anchor else []
        state_anchor = state["stable_error"]
        reason = None
        if state_anchor is not None and contact >= rules.collapse_contact and length <= rules.collapse_length_fraction:
            if tracking >= state_anchor + rules.collapse_tracking_delta:
                reason = "collapse"
        if (reason is None and row["updates"] >= rules.protection_updates
                and len(recent) >= rules.bad_windows and trend
                and all(c["tracking_error"] is not None for c in trend)
                and all(c["tracking_error"] is not None and all(e > rules.max_tracking_error
                        for e in c["class_errors"].values()) for c in recent)
                and trend[0]["tracking_error"] - min(c["tracking_error"] for c in trend) < rules.min_improvement):
            reason = "long_low_performance"
        previous = state["trigger"]
        state["trigger"] = reason
        return reason if reason != previous else None, backups

    def config(self):
        return asdict(self.rules)


def averaged_categories(rows, minimum):
    result = {}
    for index, name in enumerate(COMMAND_CLASSES):
        count = sum(r["totals"][index][0] for r in rows)
        if count >= minimum:
            linear = sum(r["totals"][index][1] for r in rows) / count
            yaw = sum(r["totals"][index][2] for r in rows) / count
            result[name] = ((linear + yaw) / 2) ** 0.5
    return result


def confirm_review(summary, num_envs, max_error, trigger):
    required = ("steady_0", "steady_0.5", "steady_1", "steady_2", "turn_left", "turn_right", "arc_left", "arc_right")
    results = summary["results"]
    if trigger == "collapse":
        return sum(results[name]["completed"] <= num_envs / 2 for name in required) >= len(required) // 2
    return all(results[name]["completed"] < num_envs or max(
        results[name]["vx_rmse_m_s"], results[name]["yaw_rmse_rad_s"],
    ) > max_error for name in required)
