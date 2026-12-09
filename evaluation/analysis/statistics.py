
from dataclasses import dataclass

import numpy as np

from evaluation.results.result import RunResult

@dataclass
class StatisticsResult:
    """
    Aggregate statistics for independent optimization runs.
    """

    algorithm_name: str
    benchmark_name: str
    function_id: int
    dimension: int

    number_of_runs: int

    best: float
    worst: float
    mean: float
    std: float
    median: float
    q1: float
    q3: float

    success_rate: float


def calculate_statistics(
    runs: list[RunResult],
    success_threshold: float = 1e-8,
) -> StatisticsResult:
    """
    Calculate statistics from independent runs.

    Errors strictly below success_threshold are treated
    as zero for statistical reporting.

    The original RunResult objects are not modified.
    """

    if not runs:
        raise ValueError(
            "runs must contain at least one RunResult."
        )

    if success_threshold < 0:
        raise ValueError(
            "success_threshold must be non-negative."
        )

    # All runs must belong to the same experiment group.
    first_run = runs[0]

    for run in runs:
        if (
            run.algorithm_name != first_run.algorithm_name
            or run.benchmark_name != first_run.benchmark_name
            or run.function_id != first_run.function_id
            or run.dimension != first_run.dimension
        ):
            raise ValueError(
                "All runs must have the same algorithm, "
                "benchmark, function and dimension."
            )

    # Collect raw errors without modifying RunResult.
    raw_errors = np.asarray(
        [run.best_error for run in runs],
        dtype=np.float64,
    )

    if not np.all(np.isfinite(raw_errors)):
        raise ValueError(
            "Run errors must be finite."
        )

    if np.any(raw_errors < 0):
        raise ValueError(
            "Run errors must be non-negative."
        )

    # Apply the reporting threshold.
    errors = raw_errors.copy()
    errors[errors < success_threshold] = 0.0

    # Descriptive statistics.
    best = float(np.min(errors))
    worst = float(np.max(errors))
    mean = float(np.mean(errors))

    # Sample standard deviation (ddof=1).
    if len(errors) >= 2:
        std = float(np.std(errors, ddof=1))
    else:
        std = 0.0

    median = float(np.median(errors))

    q1 = float(np.quantile(errors, 0.25))
    q3 = float(np.quantile(errors, 0.75))

    # Success rate is based on the original errors.
    successful_runs = np.count_nonzero(
        raw_errors < success_threshold
    )

    success_rate = (
        successful_runs / len(runs)
    ) * 100.0

    return StatisticsResult(
        algorithm_name=first_run.algorithm_name,
        benchmark_name=first_run.benchmark_name,
        function_id=first_run.function_id,
        dimension=first_run.dimension,
        number_of_runs=len(runs),
        best=best,
        worst=worst,
        mean=mean,
        std=std,
        median=median,
        q1=q1,
        q3=q3,
        success_rate=success_rate,
    )
