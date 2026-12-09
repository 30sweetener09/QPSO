
from abc import ABC, abstractmethod

import numpy as np


class Benchmark(ABC):
    """
    Base interface for continuous optimization benchmarks.

    Input:
        Population with shape (N, D)

    Output:
        Fitness values with shape (N,)
    """

    def __init__(
        self,
        function_id: int,
        dimension: int,
        lower_bound: float,
        upper_bound: float,
        optimum: float,
    ) -> None:
        if dimension <= 0:
            raise ValueError("Dimension must be positive.")

        if lower_bound >= upper_bound:
            raise ValueError("Invalid search bounds.")

        self.function_id = function_id
        self.dimension = dimension

        self.lower_bound = np.full(
            dimension, lower_bound, dtype=np.float64
        )
        self.upper_bound = np.full(
            dimension, upper_bound, dtype=np.float64
        )

        self.optimum = float(optimum)

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return lower and upper bounds."""
        return self.lower_bound.copy(), self.upper_bound.copy()

    def evaluate(self, population: np.ndarray) -> np.ndarray:
        """
        Evaluate a population of candidate solutions.

        Args:
            population: Array with shape (N, D), or one solution (D,).

        Returns:
            Fitness array with shape (N,).
        """
        X = np.asarray(population, dtype=np.float64)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.ndim != 2:
            raise ValueError(
                "Population must have shape (N, D)."
            )

        if X.shape[0] == 0:
            raise ValueError("Population must not be empty.")

        if X.shape[1] != self.dimension:
            raise ValueError(
                f"Expected dimension {self.dimension}, "
                f"received {X.shape[1]}."
            )

        if not np.isfinite(X).all():
            raise ValueError(
                "Population contains NaN or infinity."
            )

        X = np.ascontiguousarray(X)

        fitness = np.asarray(
            self._evaluate_batch(X),
            dtype=np.float64,
        )

        if fitness.shape != (X.shape[0],):
            raise ValueError(
                f"Expected fitness shape {(X.shape[0],)}, "
                f"received {fitness.shape}."
            )

        if not np.isfinite(fitness).all():
            raise ValueError(
                "Benchmark returned NaN or infinity."
            )

        return fitness

    @abstractmethod
    def _evaluate_batch(
        self,
        population: np.ndarray,
    ) -> np.ndarray:
        """Implement benchmark-specific batch evaluation."""
        raise NotImplementedError

    def __call__(self, population: np.ndarray) -> np.ndarray:
        return self.evaluate(population)
