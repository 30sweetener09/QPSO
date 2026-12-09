
from dataclasses import dataclass

import numpy as np

from evaluation.results.result import RunResult

@dataclass
class ConvergenceResult:
    """
    Aggregated convergence curves across independent runs.
    """

    algorithm_name: str
    benchmark_name: str
    function_id: int
    dimension: int

    fes: np.ndarray

    median_error: np.ndarray
    q1_error: np.ndarray
    q3_error: np.ndarray

    # Values suitable for plotting on a logarithmic y-axis.
    median_log_error: np.ndarray
    q1_log_error: np.ndarray
    q3_log_error: np.ndarray


def calculate_convergence(
    runs: list[RunResult],
    *,
    num_points: int = 200,
    success_threshold: float = 1e-8,
    plot_floor: float = 1e-16,
) -> ConvergenceResult:
    """
    Aggregate convergence histories from independent runs.

    Histories are aligned on a common FES grid using
    best-so-far step interpolation.

    Errors below success_threshold are treated as zero
    for reporting. plot_floor is applied only to values
    used for logarithmic plotting.
    """

    if not runs:
        raise ValueError(
            "runs must contain at least one RunResult."
        )

    if num_points < 2:
        raise ValueError("num_points must be at least 2.")

    if success_threshold < 0:
        raise ValueError(
            "success_threshold must be non-negative."
        )

    if plot_floor <= 0:
        raise ValueError("plot_floor must be positive.")

    first_run = runs[0]

    for run in runs:
        if (
            run.algorithm_name != first_run.algorithm_name
            or run.benchmark_name != first_run.benchmark_name
            or run.function_id != first_run.function_id
            or run.dimension != first_run.dimension
        ):
            raise ValueError(
                "All runs must belong to the same "
                "algorithm, benchmark, function and dimension."
            )

        if len(run.history_fes) == 0:
            raise ValueError(
                f"Run {run.run_id} has no convergence history."
            )

        if (
            len(run.history_fes)
            != len(run.history_best_error)
        ):
            raise ValueError(
                f"Run {run.run_id} has mismatched "
                "FES and error history lengths."
            )

        if np.any(np.diff(run.history_fes) <= 0):
            raise ValueError(
                f"Run {run.run_id} has non-increasing FES."
            )

    # Use the common FES interval shared by all runs.
    common_start = max(
        int(run.history_fes[0])
        for run in runs
    )

    common_end = min(
        int(run.history_fes[-1])
        for run in runs
    )

    if common_start > common_end:
        raise ValueError(
            "Runs do not share a valid FES interval."
        )

    fes_grid = np.linspace(
        common_start,
        common_end,
        num=num_points,
    )

    fes_grid = np.unique(
        np.round(fes_grid).astype(np.int64)
    )

    aligned_errors = []

    for run in runs:
        history_fes = np.asarray(
            run.history_fes,
            dtype=np.int64,
        )

        history_error = np.asarray(
            run.history_best_error,
            dtype=np.float64,
        )

        if not np.all(np.isfinite(history_error)):
            raise ValueError(
                f"Run {run.run_id} contains non-finite errors."
            )

        if np.any(history_error < 0):
            raise ValueError(
                f"Run {run.run_id} contains negative errors."
            )

        # Best-so-far error should not increase.
        if np.any(np.diff(history_error) > 1e-12):
            raise ValueError(
                f"Run {run.run_id} has a non-monotonic "
                "best-so-far error history."
            )

        # Apply reporting threshold without modifying RunResult.
        history_error = history_error.copy()
        history_error[
            history_error < success_threshold
        ] = 0.0

        # Step interpolation:
        # use the latest recorded value at or before each FES.
        indices = (
            np.searchsorted(
                history_fes,
                fes_grid,
                side="right",
            )
            - 1
        )

        aligned_errors.append(
            history_error[indices]
        )

    aligned_errors = np.asarray(
        aligned_errors,
        dtype=np.float64,
    )

    median_error = np.median(
        aligned_errors,
        axis=0,
    )

    q1_error = np.quantile(
        aligned_errors,
        0.25,
        axis=0,
    )

    q3_error = np.quantile(
        aligned_errors,
        0.75,
        axis=0,
    )

    # Apply a positive floor only for log-scale plotting.
    median_log_error = np.maximum(
        median_error,
        plot_floor,
    )

    q1_log_error = np.maximum(
        q1_error,
        plot_floor,
    )

    q3_log_error = np.maximum(
        q3_error,
        plot_floor,
    )

    return ConvergenceResult(
        algorithm_name=first_run.algorithm_name,
        benchmark_name=first_run.benchmark_name,
        function_id=first_run.function_id,
        dimension=first_run.dimension,
        fes=fes_grid,
        median_error=median_error,
        q1_error=q1_error,
        q3_error=q3_error,
        median_log_error=median_log_error,
        q1_log_error=q1_log_error,
        q3_log_error=q3_log_error,
    )
