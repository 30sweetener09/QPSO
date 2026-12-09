
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from evaluation.execution.experiment import ExperimentResult


class ExperimentStatus(str, Enum):
    NOT_FOUND = "not_found"
    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    MISMATCH = "mismatch"


@dataclass
class ExperimentCheckResult:
    status: ExperimentStatus
    output_dir: Path
    message: str


REQUIRED_FILES = (
    "runs.csv",
    "statistics.csv",
    "convergence.csv",
    "experiment.json",
)


def _expected_identity(experiment: ExperimentResult) -> dict[str, Any]:
    """Extract fields used to identify an experiment."""

    metadata = experiment.metadata

    return {
        "algorithm_name": experiment.algorithm_name,
        "benchmark_name": experiment.benchmark_name,
        "function_id": experiment.function_id,
        "dimension": experiment.dimension,
        "max_fes": experiment.max_fes,
        "metadata": {
            "base_seed": metadata.base_seed if metadata else None,
            "num_runs": (
                metadata.num_runs if metadata else len(experiment.runs)
            ),
            "algorithm_config": (
                metadata.algorithm_config if metadata else {}
            ),
            "benchmark_config": (
                metadata.benchmark_config if metadata else {}
            ),
        },
    }


def _stored_identity(data: dict[str, Any]) -> dict[str, Any]:
    """Extract the same identity fields from experiment.json."""

    metadata = data.get("metadata") or {}

    return {
        "algorithm_name": data.get("algorithm_name"),
        "benchmark_name": data.get("benchmark_name"),
        "function_id": data.get("function_id"),
        "dimension": data.get("dimension"),
        "max_fes": data.get("max_fes"),
        "metadata": {
            "base_seed": metadata.get("base_seed"),
            "num_runs": metadata.get("num_runs"),
            "algorithm_config": metadata.get("algorithm_config", {}),
            "benchmark_config": metadata.get("benchmark_config", {}),
        },
    }


def check_experiment_output(
    output_dir: str | Path,
    expected_experiment: ExperimentResult | None = None,
) -> ExperimentCheckResult:
    """
    Check whether an experiment result already exists.

    If expected_experiment is supplied, also compare its identity
    with the stored experiment.
    """

    output_dir = Path(output_dir)

    if not output_dir.exists():
        return ExperimentCheckResult(
            status=ExperimentStatus.NOT_FOUND,
            output_dir=output_dir,
            message="Experiment output directory does not exist.",
        )

    if not output_dir.is_dir():
        return ExperimentCheckResult(
            status=ExperimentStatus.INCOMPLETE,
            output_dir=output_dir,
            message="Output path exists but is not a directory.",
        )

    missing_files = [
        filename
        for filename in REQUIRED_FILES
        if not (output_dir / filename).is_file()
    ]

    if missing_files:
        return ExperimentCheckResult(
            status=ExperimentStatus.INCOMPLETE,
            output_dir=output_dir,
            message=f"Missing result files: {', '.join(missing_files)}",
        )

    json_path = output_dir / "experiment.json"

    try:
        with json_path.open(encoding="utf-8") as file:
            stored_data = json.load(file)
    except (OSError, json.JSONDecodeError):
        return ExperimentCheckResult(
            status=ExperimentStatus.INCOMPLETE,
            output_dir=output_dir,
            message="experiment.json cannot be read or is invalid.",
        )

    if not isinstance(stored_data, dict):
        return ExperimentCheckResult(
            status=ExperimentStatus.INCOMPLETE,
            output_dir=output_dir,
            message="experiment.json must contain a JSON object.",
        )

    if expected_experiment is not None:
        expected = _expected_identity(expected_experiment)
        stored = _stored_identity(stored_data)

        if expected != stored:
            return ExperimentCheckResult(
                status=ExperimentStatus.MISMATCH,
                output_dir=output_dir,
                message="Stored experiment does not match the expected configuration.",
            )

    return ExperimentCheckResult(
        status=ExperimentStatus.COMPLETED,
        output_dir=output_dir,
        message="A completed experiment result already exists.",
    )
