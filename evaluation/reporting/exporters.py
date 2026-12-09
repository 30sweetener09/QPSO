import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from evaluation.execution.experiment import ExperimentResult

def _ensure_parent(path: Path) -> None:
    """Create parent directory if it does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)


def export_runs_csv(
    runs,
    output_path: str | Path,
) -> None:
    """
    Export individual run results to CSV.
    """

    path = Path(output_path)
    _ensure_parent(path)

    fieldnames = [
        "algorithm_name",
        "benchmark_name",
        "function_id",
        "dimension",
        "run_id",
        "random_seed",
        "best_fitness",
        "best_error",
        "n_evaluations",
        "runtime_seconds",
    ]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for run in runs:
            writer.writerow(
                {
                    "algorithm_name": run.algorithm_name,
                    "benchmark_name": run.benchmark_name,
                    "function_id": run.function_id,
                    "dimension": run.dimension,
                    "run_id": run.run_id,
                    "random_seed": run.random_seed,
                    "best_fitness": run.best_fitness,
                    "best_error": run.best_error,
                    "n_evaluations": run.n_evaluations,
                    "runtime_seconds": run.runtime_seconds,
                }
            )


def export_statistics_csv(
    statistics,
    output_path: str | Path,
) -> None:
    """
    Export summary statistics to CSV.
    """

    path = Path(output_path)
    _ensure_parent(path)

    row = asdict(statistics)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(row.keys()),
        )
        writer.writeheader()
        writer.writerow(row)


def export_convergence_csv(
    convergence,
    output_path: str | Path,
) -> None:
    """
    Export convergence curve data to CSV.
    """

    path = Path(output_path)
    _ensure_parent(path)

    fieldnames = [
        "fes",
        "median_error",
        "q1_error",
        "q3_error",
        "median_log_error",
        "q1_log_error",
        "q3_log_error",
    ]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for index in range(len(convergence.fes)):
            writer.writerow(
                {
                    "fes": convergence.fes[index],
                    "median_error": convergence.median_error[index],
                    "q1_error": convergence.q1_error[index],
                    "q3_error": convergence.q3_error[index],
                    "median_log_error": convergence.median_log_error[index],
                    "q1_log_error": convergence.q1_log_error[index],
                    "q3_log_error": convergence.q3_log_error[index],
                }
            )


def export_experiment_json(
    experiment: ExperimentResult,
    output_path: str | Path,
    *,
    include_solutions: bool = False,
) -> None:
    """
    Export complete experiment results to JSON.

    By default, best solution vectors are omitted to keep
    the output file compact.
    """

    path = Path(output_path)
    _ensure_parent(path)

    data = {
        "algorithm_name": experiment.algorithm_name,
        "benchmark_name": experiment.benchmark_name,
        "function_id": experiment.function_id,
        "dimension": experiment.dimension,
        "max_fes": experiment.max_fes,
        "statistics": asdict(experiment.statistics),
        "convergence": {
            "fes": experiment.convergence.fes.tolist(),
            "median_error": experiment.convergence.median_error.tolist(),
            "q1_error": experiment.convergence.q1_error.tolist(),
            "q3_error": experiment.convergence.q3_error.tolist(),
            "median_log_error": (
                experiment.convergence.median_log_error.tolist()
            ),
            "q1_log_error": (
                experiment.convergence.q1_log_error.tolist()
            ),
            "q3_log_error": (
                experiment.convergence.q3_log_error.tolist()
            ),
        },
        "runs": [],
        "metadata": (
            asdict(experiment.metadata)
            if experiment.metadata is not None
            else None
        ),
    }

    for run in experiment.runs:
        run_data = {
            "algorithm_name": run.algorithm_name,
            "benchmark_name": run.benchmark_name,
            "function_id": run.function_id,
            "dimension": run.dimension,
            "run_id": run.run_id,
            "random_seed": run.random_seed,
            "best_fitness": run.best_fitness,
            "best_error": run.best_error,
            "n_evaluations": run.n_evaluations,
            "runtime_seconds": run.runtime_seconds,
            "history_fes": run.history_fes.tolist(),
            "history_best_error": run.history_best_error.tolist(),
            "metadata": run.metadata,
        }

        if include_solutions:
            run_data["best_solution"] = run.best_solution.tolist()

        data["runs"].append(run_data)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            default=_json_default,
        )
        
def _json_default(value):
    """Convert common NumPy and Path values to JSON-compatible values."""
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        f"Object of type {type(value).__name__} is not JSON serializable"
    )
    
def export_experiment(
    experiment: ExperimentResult,
    output_dir: str | Path,
    *,
    include_solutions: bool = False,
    overwrite: bool = False,
) -> Path:
    """
    Export all experiment results into a directory.

    Files:
        - runs.csv
        - statistics.csv
        - convergence.csv
        - experiment.json
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_files = [
        output_dir / "runs.csv",
        output_dir / "statistics.csv",
        output_dir / "convergence.csv",
        output_dir / "experiment.json",
    ]

    existing_files = [
        path for path in output_files if path.exists()
    ]

    if existing_files and not overwrite:
        raise FileExistsError(
            "Experiment output already exists: "
            + ", ".join(str(path) for path in existing_files)
        )

    export_runs_csv(
        experiment.runs,
        output_files[0],
    )

    export_statistics_csv(
        experiment.statistics,
        output_files[1],
    )

    export_convergence_csv(
        experiment.convergence,
        output_files[2],
    )

    export_experiment_json(
        experiment,
        output_files[3],
        include_solutions=include_solutions,
    )

    return output_dir