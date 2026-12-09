
from __future__ import annotations

from numbers import Integral

import numpy as np


class BudgetEvaluator:
    """
    Evaluate candidate solutions while enforcing an FES budget.

    Tracks:
    - Number of function evaluations (FES)
    - Best solution and fitness
    - Best error: f(x) - f*
    - Best-so-far convergence history
    """

    def __init__(self, benchmark, max_fes: int) -> None:
        if isinstance(max_fes, bool) or not isinstance(max_fes, Integral):
            raise TypeError("max_fes must be an integer.")

        if max_fes <= 0:
            raise ValueError("max_fes must be positive.")

        self.benchmark = benchmark
        self.max_fes = int(max_fes)

        # Validate benchmark metadata.
        required_attributes = (
            "dimension",
            "lower_bound",
            "upper_bound",
            "optimum",
            "evaluate",
        )

        missing_attributes = [
            name
            for name in required_attributes
            if not hasattr(benchmark, name)
        ]

        if missing_attributes:
            raise TypeError(
                "Benchmark is missing required attributes: "
                + ", ".join(missing_attributes)
            )

        if (
            isinstance(benchmark.dimension, bool)
            or not isinstance(benchmark.dimension, Integral)
        ):
            raise TypeError("benchmark.dimension must be an integer.")

        self.dimension = int(benchmark.dimension)

        if self.dimension <= 0:
            raise ValueError("benchmark.dimension must be positive.")

        self.lower_bound = np.asarray(
            benchmark.lower_bound,
            dtype=np.float64,
        )

        self.upper_bound = np.asarray(
            benchmark.upper_bound,
            dtype=np.float64,
        )

        # Support both scalar bounds and per-dimension bounds.
        if self.lower_bound.ndim == 0:
            self.lower_bound = np.full(
                self.dimension,
                self.lower_bound.item(),
                dtype=np.float64,
            )

        if self.upper_bound.ndim == 0:
            self.upper_bound = np.full(
                self.dimension,
                self.upper_bound.item(),
                dtype=np.float64,
            )

        if self.lower_bound.shape != (self.dimension,):
            raise ValueError(
                "benchmark.lower_bound must be a scalar "
                "or have shape (dimension,)."
            )

        if self.upper_bound.shape != (self.dimension,):
            raise ValueError(
                "benchmark.upper_bound must be a scalar "
                "or have shape (dimension,)."
            )

        if not np.all(np.isfinite(self.lower_bound)):
            raise ValueError("benchmark.lower_bound must contain finite values.")

        if not np.all(np.isfinite(self.upper_bound)):
            raise ValueError("benchmark.upper_bound must contain finite values.")

        if np.any(self.lower_bound >= self.upper_bound):
            raise ValueError(
                "Every lower_bound must be smaller than its upper_bound."
            )

        self.optimum = float(benchmark.optimum)

        if not np.isfinite(self.optimum):
            raise ValueError("benchmark.optimum must be finite.")

        # Evaluation counter.
        self._n_evaluations = 0

        # Best-so-far information.
        self._best_solution: np.ndarray | None = None
        self._best_fitness = float("inf")
        self._best_error = float("inf")

        # Convergence history.
        self._history_fes: list[int] = []
        self._history_best_error: list[float] = []

    @property
    def n_evaluations(self) -> int:
        return self._n_evaluations

    @property
    def remaining_fes(self) -> int:
        return self.max_fes - self._n_evaluations

    @property
    def best_solution(self) -> np.ndarray | None:
        if self._best_solution is None:
            return None

        return self._best_solution.copy()

    @property
    def best_fitness(self) -> float:
        return self._best_fitness

    @property
    def best_error(self) -> float:
        return self._best_error

    @property
    def history_fes(self) -> np.ndarray:
        return np.asarray(
            self._history_fes,
            dtype=np.int64,
        )

    @property
    def history_best_error(self) -> np.ndarray:
        return np.asarray(
            self._history_best_error,
            dtype=np.float64,
        )

    def evaluate(self, population: np.ndarray) -> np.ndarray:
        """
        Evaluate a population without exceeding the FES budget.

        Parameters
        ----------
        population:
            Candidate solutions with shape (N, D),
            or one candidate with shape (D,).

        Returns
        -------
        np.ndarray
            Fitness values with shape (N,).

        Raises
        ------
        ValueError
            If the input is invalid or the FES budget is exceeded.
        RuntimeError
            If the benchmark returns inconsistent results.
        """

        population = np.asarray(
            population,
            dtype=np.float64,
        )

        # Accept a single solution with shape (D,).
        if population.ndim == 1:
            population = population.reshape(1, -1)

        if population.ndim != 2:
            raise ValueError("population must have shape (N, D).")

        if population.shape[1] != self.dimension:
            raise ValueError(
                f"Expected dimension {self.dimension}, "
                f"got {population.shape[1]}."
            )

        batch_size = population.shape[0]

        if batch_size == 0:
            return np.empty(0, dtype=np.float64)

        if not np.all(np.isfinite(population)):
            raise ValueError("population contains NaN or infinity.")

        if batch_size > self.remaining_fes:
            raise ValueError(
                "Evaluation budget exceeded: "
                f"requested {batch_size}, "
                f"remaining {self.remaining_fes}."
            )

        population = np.ascontiguousarray(population)

        # Evaluate using the benchmark API.
        fitness = np.asarray(
            self.benchmark.evaluate(population),
            dtype=np.float64,
        )

        # Require exactly one fitness value per candidate.
        if fitness.shape != (batch_size,):
            raise RuntimeError(
                "Benchmark must return a one-dimensional array "
                "with exactly one fitness value per candidate. "
                f"Expected {(batch_size,)}, got {fitness.shape}."
            )

        if not np.all(np.isfinite(fitness)):
            raise ValueError(
                "Benchmark returned non-finite fitness values."
            )

        # Error = f(x) - f*.
        raw_errors = fitness - self.optimum

        # Allow tiny negative values caused by floating-point rounding.
        tolerance = 1e-10 * np.maximum(
            1.0,
            np.maximum(
                np.abs(fitness),
                abs(self.optimum),
            ),
        )

        if np.any(raw_errors < -tolerance):
            raise RuntimeError(
                "Benchmark returned fitness below its declared optimum. "
                "Check the benchmark implementation or optimum value."
            )

        errors = np.maximum(raw_errors, 0.0)

        # Update the evaluation counter only after validating the output.
        self._n_evaluations += batch_size

        # Update global best.
        best_index = int(np.argmin(fitness))
        batch_best_fitness = float(fitness[best_index])

        if batch_best_fitness < self._best_fitness:
            self._best_fitness = batch_best_fitness
            self._best_solution = population[best_index].copy()
            self._best_error = float(errors[best_index])

        # Record best-so-far convergence.
        self._history_fes.append(self._n_evaluations)
        self._history_best_error.append(self._best_error)

        return fitness.copy()

    def reset(self) -> None:
        """Reset evaluator state before a new independent run."""

        self._n_evaluations = 0

        self._best_solution = None
        self._best_fitness = float("inf")
        self._best_error = float("inf")

        self._history_fes.clear()
        self._history_best_error.clear()
