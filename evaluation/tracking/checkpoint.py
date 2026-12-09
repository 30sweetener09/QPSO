
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.results.result import RunResult


CHECKPOINT_SCHEMA_VERSION = "1.0"


def checkpoint_path(
    checkpoint_dir: str | Path,
    run_id: int,
) -> Path:
    """Return the path of one run checkpoint."""
    return Path(checkpoint_dir) / f"run_{run_id:04d}.json"


def _json_default(value: Any):
    """Convert NumPy and Path objects into JSON-compatible values."""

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
        f"Object of type {type(value).__name__} "
        "is not JSON serializable."
    )


def save_run_checkpoint(
    run: RunResult,
    checkpoint_dir: str | Path,
) -> Path:
    """
    Save one completed run atomically.

    A temporary file is written first and then replaced
    to reduce the risk of incomplete JSON files.
    """

    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)

    path = checkpoint_path(directory, run.run_id)

    metadata = run.metadata or {}

    data = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,

        "algorithm_name": run.algorithm_name,
        "benchmark_name": run.benchmark_name,
        "function_id": run.function_id,
        "dimension": run.dimension,

        "run_id": run.run_id,
        "random_seed": run.random_seed,

        "max_fes": metadata.get("max_fes"),
        "algorithm_config": metadata.get(
            "algorithm_config",
            {},
        ),

        "best_solution": run.best_solution.tolist(),
        "best_fitness": run.best_fitness,
        "best_error": run.best_error,

        "n_evaluations": run.n_evaluations,
        "runtime_seconds": run.runtime_seconds,

        "history_fes": run.history_fes.tolist(),
        "history_best_error": (
            run.history_best_error.tolist()
        ),

        "metadata": metadata,
    }

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}_",
        suffix=".tmp",
        dir=directory,
    )

    try:
        with os.fdopen(
            fd,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False,
                default=_json_default,
                allow_nan=False,
            )

            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_name, path)

    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass

        raise

    return path


def _is_valid_checkpoint_data(
    data: dict[str, Any],
    expected: dict[str, Any],
) -> bool:
    """Validate checkpoint identity and stored result values."""

    if data.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        return False

    # Check experiment identity and configuration.
    for key, expected_value in expected.items():
        if data.get(key) != expected_value:
            return False

    try:
        dimension = int(data["dimension"])
        max_fes = int(data["max_fes"])

        solution = np.asarray(
            data["best_solution"],
            dtype=np.float64,
        )

        history_fes = np.asarray(
            data["history_fes"],
            dtype=np.int64,
        )

        history_errors = np.asarray(
            data["history_best_error"],
            dtype=np.float64,
        )

        best_fitness = float(data["best_fitness"])
        best_error = float(data["best_error"])
        runtime_seconds = float(data["runtime_seconds"])

        n_evaluations = int(data["n_evaluations"])

    except (KeyError, TypeError, ValueError, OverflowError):
        return False

    # Validate dimensions and evaluation budget.
    if dimension <= 0 or max_fes <= 0:
        return False

    if solution.shape != (dimension,):
        return False

    if n_evaluations <= 0 or n_evaluations > max_fes:
        return False

    # Validate numerical values.
    if not np.all(np.isfinite(solution)):
        return False

    if not np.isfinite(best_fitness):
        return False

    if not np.isfinite(best_error) or best_error < 0:
        return False

    if not np.isfinite(runtime_seconds) or runtime_seconds < 0:
        return False

    # Validate convergence history.
    if history_fes.ndim != 1:
        return False

    if history_errors.ndim != 1:
        return False

    if len(history_fes) == 0:
        return False

    if len(history_fes) != len(history_errors):
        return False

    if history_fes[0] <= 0:
        return False

    if np.any(np.diff(history_fes) <= 0):
        return False

    if history_fes[-1] > n_evaluations:
        return False

    if history_fes[-1] > max_fes:
        return False

    if not np.all(np.isfinite(history_errors)):
        return False

    if np.any(history_errors < 0):
        return False

    # Best-so-far error cannot increase.
    if np.any(np.diff(history_errors) > 1e-12):
        return False

    if not np.isclose(
        history_errors[-1],
        best_error,
        rtol=1e-9,
        atol=1e-12,
    ):
        return False

    return True


def load_run_checkpoint(
    path: str | Path,
    *,
    expected: dict[str, Any],
) -> RunResult | None:
    """
    Load a valid checkpoint.

    Return None if the file does not exist, is corrupted,
    contains invalid values, or belongs to another experiment.
    """

    path = Path(path)

    try:
        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        if not isinstance(data, dict):
            return None

        if not _is_valid_checkpoint_data(data, expected):
            return None

        return RunResult(
            algorithm_name=data["algorithm_name"],
            benchmark_name=data["benchmark_name"],
            function_id=int(data["function_id"]),
            dimension=int(data["dimension"]),
            run_id=int(data["run_id"]),
            random_seed=int(data["random_seed"]),

            best_solution=np.asarray(
                data["best_solution"],
                dtype=np.float64,
            ),

            best_fitness=float(data["best_fitness"]),
            best_error=float(data["best_error"]),

            n_evaluations=int(data["n_evaluations"]),
            runtime_seconds=float(data["runtime_seconds"]),

            history_fes=np.asarray(
                data["history_fes"],
                dtype=np.int64,
            ),

            history_best_error=np.asarray(
                data["history_best_error"],
                dtype=np.float64,
            ),

            metadata=data.get("metadata") or {},
        )

    except (
        OSError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
    ):
        return None
