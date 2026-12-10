"""Compare raw and executed-command action-rate penalties from the same Go2 checkpoint."""

from train_gain import run, training_parser

# Legacy env.pkl files resolve this symbol by its original module name.
from go2_gain.rewards import effective_action_rate as effective_action_rate


def main():
    parser = training_parser(__doc__)
    parser.set_defaults(max_iterations=None)
    args = parser.parse_args()
    if any(value is None for value in (args.resume, args.log_dir, args.max_iterations, args.action_rate)):
        parser.error("Specify --resume, --log_dir, --max_iterations, and --action-rate for each trial.")
    run(args)


if __name__ == "__main__":
    main()
