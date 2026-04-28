"""
CLI entry point for running experiments.

Usage:
    uv run src/run.py --exp 07
    uv run src/run.py --exp 03,07
    uv run src/run.py --exp all
    uv run src/run.py --exp 01 --data-dir data --exp-dir data/experiments
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import os
import sys

EXPERIMENT_REGISTRY = {
    "01": "src.experiments.exp_01",
    "02": "src.experiments.exp_02",
    "03": "src.experiments.exp_03",
    "04": "src.experiments.exp_04",
    "05": "src.experiments.exp_05",
    "06": "src.experiments.exp_06",
    "07": "src.experiments.exp_07",
    "08": "src.experiments.exp_08",
    "09": "src.experiments.exp_09",
    "10": "src.experiments.exp_10",
    "11": "src.experiments.exp_11",
    "12": "src.experiments.exp_12",
}


def run_experiment(exp_id: str, data_dir: str, base_exp_dir: str) -> dict:
    if exp_id not in EXPERIMENT_REGISTRY:
        raise ValueError(f"Unknown experiment ID: '{exp_id}'. "
                         f"Valid IDs: {sorted(EXPERIMENT_REGISTRY.keys())}")

    module = importlib.import_module(EXPERIMENT_REGISTRY[exp_id])
    exp_cls = module.Experiment

    timestamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    run_dir = os.path.join(base_exp_dir, f"exp{exp_id}", timestamp)
    os.makedirs(run_dir, exist_ok=True)

    exp = exp_cls(data_dir=data_dir, run_dir=run_dir)
    return exp.run()


def main():
    parser = argparse.ArgumentParser(
        description="Run Two-Tower recommendation experiments.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  uv run src/run.py --exp 07
  uv run src/run.py --exp 03,07
  uv run src/run.py --exp all
        """,
    )
    parser.add_argument(
        "--exp",
        required=True,
        help="Experiment ID(s): '07', '03,07', or 'all'.",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Root data directory (default: data).",
    )
    parser.add_argument(
        "--exp-dir",
        default="output/experiments",
        help="Base directory for experiment artifacts (default: output/experiments).",
    )
    args = parser.parse_args()

    if args.exp.lower() == "all":
        exp_ids = sorted(EXPERIMENT_REGISTRY.keys())
    else:
        exp_ids = [e.strip() for e in args.exp.split(",")]

    all_metrics = {}
    for exp_id in exp_ids:
        print(f"\n{'#' * 60}")
        print(f"# Running experiment {exp_id}")
        print(f"{'#' * 60}")
        try:
            metrics = run_experiment(exp_id, args.data_dir, args.exp_dir)
            all_metrics[exp_id] = metrics
        except Exception as e:
            print(f"ERROR in experiment {exp_id}: {e}", file=sys.stderr)
            raise

    if len(all_metrics) > 1:
        print(f"\n{'=' * 60}")
        print("Summary of all runs:")
        print(f"{'=' * 60}")
        for exp_id, metrics in all_metrics.items():
            ndcg10 = metrics.get("NDCG@10", float("nan"))
            recall10 = metrics.get("Recall@10", float("nan"))
            print(f"  exp{exp_id}: NDCG@10={ndcg10:.4f}  Recall@10={recall10:.4f}")

    return all_metrics


if __name__ == "__main__":
    main()
