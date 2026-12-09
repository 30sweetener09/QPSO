
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluation.results import RunResult
from evaluation.analysis import calculate_statistics


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze optimization experiment results."
    )

    parser.add_argument(
        "--input",
        type=str,
        nargs="+",
        required=True,
        help="JSON files or directories containing experiment results.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="experiments/analysis/summary.csv",
    )
    parser.add_argument(
        "--success-threshold",
        type=float,
        default=1e-8,
    )

    return parser.parse_args()


def discover_json_files(input_paths):
    """Collect experiment JSON files from files and directories."""

    json_files = []

    for input_path in input_paths:
        path = Path(input_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Input path does not exist: {path}"
            )

        if path.is_file():
            if path.suffix.lower() != ".json":
                raise ValueError(
                    f"Expected a JSON file: {path}"
                )

            json_files.append(path)

        elif path.is_dir():
            json_files.extend(path.rglob("experiment.json"))

    # Remove duplicates and sort paths.
    return sorted(set(json_files))


def load_experiment(path: Path):
    """Load one experiment JSON file."""

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    required_fields = {
        "algorithm_name",
        "benchmark_name",
        "function_id",
        "dimension",
        "runs",
    }

    missing_fields = required_fields - data.keys()

    if missing_fields:
        raise ValueError(
            f"{path} is missing fields: {sorted(missing_fields)}"
        )

    if not data["runs"]:
        raise ValueError(
            f"{path} contains no run results."
        )

    return data


def reconstruct_runs(data):
    """
    Reconstruct RunResult objects from exported raw run data.

    Best solutions may be absent because the exporter omits
    them by default. Statistics do not require those vectors,
    so an empty array is sufficient here.
    """

    runs = []

    for run_data in data["runs"]:
        run = RunResult(
            algorithm_name=run_data["algorithm_name"],
            benchmark_name=run_data["benchmark_name"],
            function_id=run_data["function_id"],
            dimension=run_data["dimension"],
            run_id=run_data["run_id"],
            random_seed=run_data["random_seed"],
            best_solution=np.asarray(
                run_data.get("best_solution", []),
                dtype=np.float64,
            ),
            best_fitness=run_data["best_fitness"],
            best_error=run_data["best_error"],
            n_evaluations=run_data["n_evaluations"],
            runtime_seconds=run_data["runtime_seconds"],
            history_fes=np.asarray(
                run_data.get("history_fes", []),
                dtype=np.int64,
            ),
            history_best_error=np.asarray(
                run_data.get("history_best_error", []),
                dtype=np.float64,
            ),
            metadata=run_data.get("metadata", {}),
        )

        runs.append(run)

    return runs


def analyze_file(path: Path, success_threshold: float):
    """Calculate statistics for one experiment."""

    data = load_experiment(path)
    runs = reconstruct_runs(data)

    statistics = calculate_statistics(
        runs,
        success_threshold=success_threshold,
    )

    return statistics


def export_summary(statistics_list, output_path: Path):
    """Export aggregated statistics to CSV."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "algorithm_name",
        "benchmark_name",
        "function_id",
        "dimension",
        "number_of_runs",
        "best",
        "worst",
        "mean",
        "std",
        "median",
        "q1",
        "q3",
        "success_rate",
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for statistics in statistics_list:
            writer.writerow({
                field: getattr(statistics, field)
                for field in fieldnames
            })



def main():
    args = parse_args()

    if args.success_threshold < 0:
        raise ValueError(
            "--success-threshold must be non-negative."
        )

    json_files = discover_json_files(args.input)

    if not json_files:
        raise FileNotFoundError(
            "No experiment.json files were found."
        )

    # Group statistics by algorithm, benchmark and dimension.
    grouped_statistics = {}

    for path in json_files:
        statistics = analyze_file(
            path,
            success_threshold=args.success_threshold,
        )

        key = (
            statistics.algorithm_name.lower(),
            statistics.benchmark_name.lower(),
            statistics.dimension,
        )

        grouped_statistics.setdefault(key, []).append(statistics)

        print(
            f"{statistics.algorithm_name} | "
            f"{statistics.benchmark_name} | "
            f"F{statistics.function_id} | "
            f"D={statistics.dimension}"
        )

    # Export one CSV per dimension.
    for (algorithm, benchmark, dimension), statistics_list in (
        sorted(grouped_statistics.items())
    ):
        output_path = (
            Path(args.output)
            / benchmark
            / f"D{dimension}_summary.csv"
        )

        export_summary(
            statistics_list,
            output_path,
        )

        print(
            f"\nSaved {len(statistics_list)} experiments: "
            f"{output_path}"
        )

    print("\nAnalysis completed.")
    print(
        f"Total experiments analyzed: "
        f"{sum(len(items) for items in grouped_statistics.values())}"
    )


if __name__ == "__main__":
    main()
