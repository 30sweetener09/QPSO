from dataclasses import dataclass

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon


@dataclass
class WilcoxonResult:
    algorithm_a: str
    algorithm_b: str
    statistic: float
    p_value: float
    significance: str


@dataclass
class FriedmanResult:
    algorithm_names: list[str]
    statistic: float
    p_value: float
    mean_ranks: dict[str, float]


def compare_wilcoxon(
    errors_a: list[float] | np.ndarray,
    errors_b: list[float] | np.ndarray,
    *,
    algorithm_a: str,
    algorithm_b: str,
    alpha: float = 0.05,
) -> WilcoxonResult:
    """
    Compare two algorithms using paired Wilcoxon
    signed-rank test.

    Each pair must represent the same benchmark
    function and experimental condition.
    """

    a = np.asarray(errors_a, dtype=np.float64)
    b = np.asarray(errors_b, dtype=np.float64)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Inputs must be one-dimensional")

    if a.shape != b.shape:
        raise ValueError("Both algorithms must have equal run counts")

    if a.size < 2:
        raise ValueError("At least two paired observations are required")

    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Errors must be finite")

    if np.any(a < 0) or np.any(b < 0):
        raise ValueError("Optimization errors must be non-negative")

    differences = a - b

    if np.all(differences == 0):
        statistic = 0.0
        p_value = 1.0
    else:
        result = wilcoxon(
            a,
            b,
            alternative="two-sided",
            zero_method="wilcox",
        )

        statistic = float(result.statistic)
        p_value = float(result.pvalue)

    if p_value < alpha:
        if np.median(a) < np.median(b):
            significance = "+"
        else:
            significance = "-"
    else:
        significance = "="

    return WilcoxonResult(
        algorithm_a=algorithm_a,
        algorithm_b=algorithm_b,
        statistic=statistic,
        p_value=p_value,
        significance=significance,
    )


def compare_friedman(
    errors_by_algorithm: dict[str, list[float] | np.ndarray],
) -> FriedmanResult:
    """
    Compare multiple algorithms across the same set
    of benchmark functions using the Friedman test.

    Input shape:
        {
            "PSO": [error_f1, error_f2, ...],
            "GA":  [error_f1, error_f2, ...],
            "DE":  [error_f1, error_f2, ...],
        }
    """

    if len(errors_by_algorithm) < 3:
        raise ValueError(
            "Friedman test requires at least three algorithms"
        )

    algorithm_names = list(errors_by_algorithm.keys())

    arrays = [
        np.asarray(errors_by_algorithm[name], dtype=np.float64)
        for name in algorithm_names
    ]

    if any(array.ndim != 1 for array in arrays):
        raise ValueError("Each input must be one-dimensional")

    lengths = {array.size for array in arrays}

    if len(lengths) != 1:
        raise ValueError(
            "All algorithms must be evaluated on the same functions"
        )

    if arrays[0].size < 2:
        raise ValueError(
            "At least two benchmark functions are required"
        )

    for array in arrays:
        if not np.all(np.isfinite(array)):
            raise ValueError("Errors must be finite")

        if np.any(array < 0):
            raise ValueError(
                "Optimization errors must be non-negative"
            )

    statistic, p_value = friedmanchisquare(*arrays)

    # Rank each benchmark function independently.
    # Smaller error receives rank 1.
    rank_matrix = np.vstack(arrays).T

    ranks = np.empty_like(rank_matrix)

    for row_index, row in enumerate(rank_matrix):
        order = np.argsort(row, kind="stable")
        sorted_values = row[order]

        start = 0

        while start < len(row):
            end = start + 1

            while (
                end < len(row)
                and sorted_values[end] == sorted_values[start]
            ):
                end += 1

            average_rank = (start + 1 + end) / 2.0

            ranks[row_index, order[start:end]] = average_rank
            start = end

    mean_ranks = {
        name: float(np.mean(ranks[:, index]))
        for index, name in enumerate(algorithm_names)
    }

    return FriedmanResult(
        algorithm_names=algorithm_names,
        statistic=float(statistic),
        p_value=float(p_value),
        mean_ranks=mean_ranks,
    )