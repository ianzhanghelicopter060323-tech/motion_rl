"""Compare raw and executed-command action-rate penalties from the same Go2 checkpoint."""

from train_gain import run, training_parser


def effective_action_rate(env):
    """Use executed setpoint changes in the original dimensionless action units."""
    from go2_gain.control import joint_setpoints

    term = env.action_manager.get_term("joint_gain")
    robot = env.scene[term.cfg.asset_name]
    cfg = term.cfg
    previous_pos, previous_kp, previous_kd = joint_setpoints(
        env.action_manager.prev_action, robot.data.default_joint_pos,
        term._base_kp, term._base_kd, cfg.pos_scale, cfg.gain_scale,
        cfg.kp_range, cfg.kd_range,
    )
    lower, upper = robot.data.soft_joint_pos_limits.unbind(dim=-1)
    previous_pos = previous_pos.clamp(min=lower, max=upper)
    pos_delta = (term.q_ref - previous_pos) / cfg.pos_scale
    kp_delta = (term.kp - previous_kp) / cfg.gain_scale
    kd_delta = (term.kd - previous_kd) / cfg.gain_scale
    return (pos_delta.square() + kp_delta.square() + kd_delta.square()).sum(dim=-1)


def configure_trial(cfg, args):
    from isaaclab_tasks.manager_based.locomotion.velocity import mdp

    cfg.rewards.action_rate.func = (
        effective_action_rate if args.action_rate == "effective" else mdp.action_rate_l2
    )


def main():
    parser = training_parser(__doc__)
    parser.set_defaults(max_iterations=None)
    parser.add_argument("--action-rate", choices=("raw", "effective"), required=True)
    args = parser.parse_args()
    if any(value is None for value in (args.resume, args.log_dir, args.max_iterations)):
        parser.error("Specify --resume, --log_dir, and --max_iterations for each trial.")
    # Keep the reward callable importable when checkpoint configs are reloaded.
    from action_rate_ablation import configure_trial

    run(args, configure_env=configure_trial)


if __name__ == "__main__":
    main()
