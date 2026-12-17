"""
Grey Wolf Optimizer (GWO).

Reference:
    S. Mirjalili, S. M. Mirjalili, A. Lewis (2014). Grey Wolf Optimizer.
    Advances in Engineering Software, 69, 46-61.

Algorithm (as in the paper):
- The coefficient a decreases linearly from 2 to 0 (Eq. 3.3).
- Each wolf moves to the average of three steps taken towards the
  alpha, beta and delta wolves (Eq. 3.5-3.7), with A = 2 a r1 - a and
  C = 2 r2 drawn per wolf and per dimension.

Team conventions:
- a follows consumed FES (n_evaluations / max_fes), not the
  iteration count.
- Alpha, beta and delta are the three best solutions found so far,
  kept across iterations as in the authors' reference code.
- New positions are clipped to the bounds.
- If a batch would exceed the remaining FES budget, only its first
  candidates are evaluated and the rest are treated as +inf.
"""

import numpy as np

from algorithms.base import Algorithm


class GWO(Algorithm):
    """Grey Wolf Optimizer."""

    algorithm_name = "GWO"

    def __init__(self, population_size: int = 30):
        super().__init__(population_size=population_size)

        if population_size < 3:
            raise ValueError(
                "population_size must be at least 3 "
                "(alpha, beta and delta wolves)."
            )

        self.population_size = population_size

    def optimize(self, evaluator, rng: np.random.Generator) -> None:
        dimension = evaluator.dimension

        lower = np.broadcast_to(
            np.asarray(evaluator.lower_bound, dtype=np.float64),
            (dimension,),
        )
        upper = np.broadcast_to(
            np.asarray(evaluator.upper_bound, dtype=np.float64),
            (dimension,),
        )

        if np.any(lower >= upper):
            raise ValueError("Every lower bound must be < upper bound")

        n = self.population_size

        positions = rng.uniform(lower, upper, (n, dimension))
        fitness = _evaluate_within_budget(evaluator, positions)

        leaders, leader_fitness = _best_three(
            positions,
            fitness,
            np.empty((0, dimension)),
            np.empty(0),
        )

        while evaluator.remaining_fes > 0:
            progress = min(evaluator.n_evaluations / evaluator.max_fes, 1.0)
            a = 2.0 * (1.0 - progress)

            steps = []

            for leader in leaders:
                A = 2 * a * rng.random((n, dimension)) - a
                C = 2 * rng.random((n, dimension))
                steps.append(leader - A * np.abs(C * leader - positions))

            positions = np.clip(np.mean(steps, axis=0), lower, upper)
            fitness = _evaluate_within_budget(evaluator, positions)

            leaders, leader_fitness = _best_three(
                positions,
                fitness,
                leaders,
                leader_fitness,
            )


def _best_three(
    positions: np.ndarray,
    fitness: np.ndarray,
    leaders: np.ndarray,
    leader_fitness: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the three best solutions among the leaders and new wolves."""

    all_positions = np.vstack([leaders, positions])
    all_fitness = np.concatenate([leader_fitness, fitness])
    order = np.argsort(all_fitness, kind="stable")[:3]

    return all_positions[order].copy(), all_fitness[order].copy()


def _evaluate_within_budget(evaluator, population: np.ndarray) -> np.ndarray:
    """Evaluate as many candidates as the budget allows; the rest get +inf."""

    fitness = np.full(len(population), np.inf)
    count = min(len(population), evaluator.remaining_fes)

    if count > 0:
        fitness[:count] = evaluator.evaluate(population[:count])

    return fitness
