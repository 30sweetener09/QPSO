
from numbers import Integral

import numpy as np


def build_benchmark_config(
    benchmark,
    *,
    benchmark_name: str,
    function_id: int,
    dimension: int,
    max_fes: int,
    error_threshold: float = 1e-8,
) -> dict:
    """
    Build a reproducibility configuration for a benchmark experiment.
    """

    if not isinstance(benchmark_name, str) or not benchmark_name.strip():
        raise ValueError("benchmark_name must be a non-empty string.")

    if benchmark.dimension != dimension:
        raise ValueError("Benchmark dimension does not match.")

    if benchmark.function_id != function_id:
        raise ValueError("Benchmark function_id does not match.")

    if (
        isinstance(max_fes, bool)
        or not isinstance(max_fes, Integral)
        or max_fes < 1
    ):
        raise ValueError("max_fes must be a positive integer.")

    if not np.isfinite(error_threshold) or error_threshold <= 0:
        raise ValueError("error_threshold must be positive and finite.")

    lower_bound, upper_bound = benchmark.bounds

    lower_bound = np.asarray(lower_bound, dtype=np.float64)
    upper_bound = np.asarray(upper_bound, dtype=np.float64)

    expected_shape = (dimension,)

    if lower_bound.shape != expected_shape:
        raise ValueError("Invalid lower_bound shape.")

    if upper_bound.shape != expected_shape:
        raise ValueError("Invalid upper_bound shape.")

    if not np.isfinite(lower_bound).all():
        raise ValueError("lower_bound contains non-finite values.")

    if not np.isfinite(upper_bound).all():
        raise ValueError("upper_bound contains non-finite values.")

    if np.any(lower_bound >= upper_bound):
        raise ValueError("Invalid search bounds.")

    return {
        "benchmark_name": benchmark_name.strip(),
        "function_id": int(function_id),
        "dimension": int(dimension),
        "lower_bound": lower_bound.tolist(),
        "upper_bound": upper_bound.tolist(),
        "optimum": float(benchmark.optimum),
        "max_fes": int(max_fes),
        "error_threshold": float(error_threshold),
    }
