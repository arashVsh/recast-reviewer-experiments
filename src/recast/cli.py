from __future__ import annotations

import argparse
import json

from .config import load_config, matrix_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the RECAST reproduction pipeline."
    )
    parser.add_argument(
        "command", choices=("run", "aggregate"), nargs="?", default="run"
    )
    parser.add_argument("--config", default="configs/full.toml")
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate and print the matrix only."
    )
    parser.add_argument("--force-evaluation", action="store_true")
    parser.add_argument("--device", default=None, help="Override auto/cuda/cpu/mps.")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Override DataLoader workers; use 0 on shared servers to avoid file-descriptor exhaustion.",
    )
    parser.add_argument(
        "--max-eval-samples",
        type=int,
        default=None,
        help="Debug-only evaluation cap; 0 uses the full test split.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    arguments = build_parser().parse_args(argv)
    config = load_config(arguments.config)
    # Aggregation must address the same protocol as the corresponding run.
    for option, key in ((arguments.workers, "workers"),
                        (arguments.max_eval_samples, "max_eval_samples")):
        if option is not None:
            if option < 0:
                raise ValueError(f"{key} cannot be negative")
            config.raw["runtime"][key] = option
    if arguments.dry_run:
        print(json.dumps(matrix_summary(config), indent=2))
        return

    # Import torch-dependent modules only for an actual run. Matrix validation and
    # aggregation remain available before the ML environment is installed.
    if arguments.command == "aggregate":
        from .results import ResultStore

        from .utils import exclusive_lock
        from .reporting import write_report
        run_dir = config.path("artifacts") / config.fingerprint
        with exclusive_lock(config.path("results").with_suffix(".run.lock")):
            store = ResultStore(config.path("results"), run_dir, config.seeds,
                                (e.key for e in config.experiments()))
            store.aggregate()
            write_report(config, store)
        print(config.path("results"))
        return

    from .runner import ProjectRunner

    runner = ProjectRunner(
        config,
        device_override=arguments.device,
        workers_override=arguments.workers,
        force_evaluation=arguments.force_evaluation,
        max_eval_samples=arguments.max_eval_samples,
    )
    try:
        runner.run()
    except KeyboardInterrupt:
        print("\nStopped. Completed experiments are saved. Run the same command to resume; "
              "unfinished training resumes from its last saved epoch.")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
