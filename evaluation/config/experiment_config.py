
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class ExperimentConfig:
    """
    Validated configuration for a benchmark experiment.
    """

    benchmark_name: str
    function_ids: tuple[int, ...]
    dimensions: tuple[int, ...]
    num_runs: int
    base_seed: int

    # FES budget for each dimension.
    max_fes_by_dimension: Mapping[int, int]

    def __post_init__(self) -> None:
        # Validate benchmark name.
        if (
            not isinstance(self.benchmark_name, str)
            or not self.benchmark_name.strip()
        ):
            raise ValueError(
                "benchmark_name must be a non-empty string."
            )

        # Normalize sequences to tuples.
        function_ids = tuple(self.function_ids)
        dimensions = tuple(self.dimensions)

        if not function_ids:
            raise ValueError("function_ids must not be empty.")

        if not dimensions:
            raise ValueError("dimensions must not be empty.")

        # Validate function identifiers.
        for function_id in function_ids:
            if (
                isinstance(function_id, bool)
                or not isinstance(function_id, Integral)
            ):
                raise TypeError(
                    "All function_ids must be integers."
                )

            if function_id <= 0:
                raise ValueError(
                    "All function_ids must be positive."
                )

        if len(set(function_ids)) != len(function_ids):
            raise ValueError(
                "function_ids must not contain duplicates."
            )

        # Validate dimensions.
        for dimension in dimensions:
            if (
                isinstance(dimension, bool)
                or not isinstance(dimension, Integral)
            ):
                raise TypeError(
                    "All dimensions must be integers."
                )

            if dimension <= 0:
                raise ValueError(
                    "All dimensions must be positive."
                )

        if len(set(dimensions)) != len(dimensions):
            raise ValueError(
                "dimensions must not contain duplicates."
            )

        # Validate number of runs.
        if (
            isinstance(self.num_runs, bool)
            or not isinstance(self.num_runs, Integral)
        ):
            raise TypeError("num_runs must be an integer.")

        if self.num_runs <= 0:
            raise ValueError("num_runs must be positive.")

        # Validate random seed.
        if (
            isinstance(self.base_seed, bool)
            or not isinstance(self.base_seed, Integral)
        ):
            raise TypeError("base_seed must be an integer.")

        if self.base_seed < 0:
            raise ValueError(
                "base_seed must be non-negative."
            )

        # Validate FES budgets.
        budgets = dict(self.max_fes_by_dimension)

        for dimension, max_fes in budgets.items():
            if (
                isinstance(dimension, bool)
                or not isinstance(dimension, Integral)
            ):
                raise TypeError(
                    "FES budget dimension keys must be integers."
                )

            if (
                isinstance(max_fes, bool)
                or not isinstance(max_fes, Integral)
            ):
                raise TypeError(
                    "All FES budgets must be integers."
                )

            if max_fes <= 0:
                raise ValueError(
                    "All FES budgets must be positive."
                )

        configured_dimensions = set(dimensions)
        budget_dimensions = set(budgets)

        missing_dimensions = configured_dimensions - budget_dimensions
        extra_dimensions = budget_dimensions - configured_dimensions

        if missing_dimensions:
            raise ValueError(
                "Missing FES budgets for dimensions: "
                f"{sorted(missing_dimensions)}."
            )

        if extra_dimensions:
            raise ValueError(
                "FES budgets contain unsupported dimensions: "
                f"{sorted(extra_dimensions)}."
            )

        # Store normalized immutable values.
        object.__setattr__(
            self,
            "benchmark_name",
            self.benchmark_name.strip(),
        )

        object.__setattr__(
            self,
            "function_ids",
            tuple(int(value) for value in function_ids),
        )

        object.__setattr__(
            self,
            "dimensions",
            tuple(int(value) for value in dimensions),
        )

        object.__setattr__(
            self,
            "num_runs",
            int(self.num_runs),
        )

        object.__setattr__(
            self,
            "base_seed",
            int(self.base_seed),
        )

        object.__setattr__(
            self,
            "max_fes_by_dimension",
            MappingProxyType(
                {
                    int(dimension): int(max_fes)
                    for dimension, max_fes in budgets.items()
                }
            ),
        )

    def get_max_fes(self, dimension: int) -> int:
        """
        Return the maximum number of function evaluations
        for the given dimension.
        """

        if dimension not in self.dimensions:
            raise ValueError(
                f"Dimension {dimension} is not supported "
                f"by {self.benchmark_name}."
            )

        return self.max_fes_by_dimension[dimension]

    def is_function_supported(self, function_id: int) -> bool:
        """Return whether a function identifier is supported."""

        return function_id in self.function_ids


CEC2017_CONFIG = ExperimentConfig(
    benchmark_name="CEC2017",
    function_ids=tuple(
        function_id
        for function_id in range(1, 31)
        if function_id != 2
    ),
    dimensions=(10, 30, 50, 100),
    num_runs=30,
    base_seed=42,
    max_fes_by_dimension={
        10: 100_000,
        30: 300_000,
        50: 500_000,
        100: 1_000_000,
    },
)


CEC2022_CONFIG = ExperimentConfig(
    benchmark_name="CEC2022",
    function_ids=tuple(range(1, 13)),
    dimensions=(10, 20),
    num_runs=30,
    base_seed=42,
    max_fes_by_dimension={
        10: 200_000,
        20: 1_000_000,
    },
)
