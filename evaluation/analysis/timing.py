
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import numpy as np


@dataclass
class TimingComplexityResult:
    """
    Result of a T0 / T1 / T2 timing protocol.
    """

    t0_seconds: float
    t1_seconds: float
    t2_samples_seconds: list[float]

    t2_mean_seconds: float
    normalized_complexity: float


def measure_runtime(
    function: Callable[[], object],
    *,
    repetitions: int = 1,
) -> list[float]:
    """
    Measure the runtime of a callable.

    Returns one runtime value per repetition, in seconds.
    """

    if repetitions < 1:
        raise ValueError(
            "repetitions must be at least 1."
        )

    runtimes = []

    for _ in range(repetitions):
        start_time = perf_counter()

        function()

        elapsed = perf_counter() - start_time
        runtimes.append(elapsed)

    return runtimes


def calculate_timing_complexity(
    *,
    t0_seconds: float,
    t1_seconds: float,
    t2_samples_seconds: list[float],
) -> TimingComplexityResult:
    """
    Calculate normalized computational complexity.

    Formula:
        complexity = (mean(T2) - T1) / T0
    """

    if t0_seconds <= 0:
        raise ValueError("T0 must be positive.")

    if t1_seconds < 0:
        raise ValueError("T1 must be non-negative.")

    if not t2_samples_seconds:
        raise ValueError(
            "At least one T2 measurement is required."
        )

    t2_samples = np.asarray(
        t2_samples_seconds,
        dtype=np.float64,
    )

    if not np.all(np.isfinite(t2_samples)):
        raise ValueError(
            "T2 measurements must be finite."
        )

    if np.any(t2_samples < 0):
        raise ValueError(
            "T2 measurements must be non-negative."
        )

    t2_mean = float(np.mean(t2_samples))

    normalized_complexity = (
        t2_mean - t1_seconds
    ) / t0_seconds

    return TimingComplexityResult(
        t0_seconds=float(t0_seconds),
        t1_seconds=float(t1_seconds),
        t2_samples_seconds=t2_samples.tolist(),
        t2_mean_seconds=t2_mean,
        normalized_complexity=float(
            normalized_complexity
        ),
    )
