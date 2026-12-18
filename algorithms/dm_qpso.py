"""
QPSO with a diversity migration strategy (DM-QPSO).

Reference:
    C. Gong, N. Zhou, S. Xia, S. Huang (2024). Quantum particle swarm
    optimization algorithm based on diversity migration strategy.
    Future Generation Computer Systems, 157, 445-458.
    https://doi.org/10.1016/j.future.2024.04.008


Algorithm: every iteration is one QPSO iteration (alpha decreases
linearly from 1.0 to 0.5, population size 40), followed by a migration:
- Compute the mean Hamming distance from each personal best to the
  others (Eq. 18).
- If there are at most 2 distinct distances, the particle with the
  worst current position moves to the best current position. Otherwise
  the particle with the smallest mean distance moves there.

Interpretation (the paper is not explicit):
- The Hamming distance of two real vectors is the number of coordinates
  that are not exactly equal.
- Migration replaces only the current position, not the personal best,
  and consumes no FES.

Team conventions:
- alpha follows consumed FES (n_evaluations / max_fes), not the
  iteration count.
- New positions are clipped to the bounds.
- If a batch would exceed the remaining FES budget, only its first
  candidates are evaluated and the rest are treated as +inf.
"""

import numpy as np

from algorithms.base import Algorithm


class DMQPSO(Algorithm):
    """QPSO with a diversity migration strategy."""

    algorithm_name = "DM-QPSO"

    def __init__(
        self,
        population_size: int = 40,
        alpha_start: float = 1.0,
        alpha_end: float = 0.5,
    ):
        super().__init__(
            population_size=population_size,
            alpha_start=alpha_start,
            alpha_end=alpha_end,
        )

        if population_size < 2:
            raise ValueError("population_size must be at least 2.")

        if alpha_end <= 0:
            raise ValueError("alpha_end must be positive.")

        if alpha_start < alpha_end:
            raise ValueError("alpha_start must be >= alpha_end.")

        self.population_size = population_size
        self.alpha_start = alpha_start
        self.alpha_end = alpha_end

    def optimize(self, evaluator, rng: np.random.Generator) -> None:
        dimension = evaluator.dimension
        lower = np.broadcast_to(evaluator.lower_bound, (dimension,))
        upper = np.broadcast_to(evaluator.upper_bound, (dimension,))
        shape = (self.population_size, dimension)

        positions = rng.uniform(lower, upper, shape)
        fitness = _evaluate_within_budget(evaluator, positions)

        pbest = positions.copy()
        pbest_fitness = fitness.copy()

        while evaluator.remaining_fes > 0:
            progress = evaluator.n_evaluations / evaluator.max_fes
            alpha = self.alpha_end + (
                self.alpha_start - self.alpha_end
            ) * (1.0 - progress)

            mbest = pbest.mean(axis=0)
            gbest = pbest[np.argmin(pbest_fitness)]

            phi = rng.random(shape)
            attractors = phi * pbest + (1.0 - phi) * gbest

            # 1 - random() lies in (0, 1], so the logarithm is finite.
            u = 1.0 - rng.random(shape)
            signs = np.where(rng.random(shape) < 0.5, 1.0, -1.0)

            positions = np.clip(
                attractors
                + signs * alpha * np.abs(mbest - positions) * -np.log(u),
                lower,
                upper,
            )
            fitness = _evaluate_within_budget(evaluator, positions)

            improved = fitness < pbest_fitness
            pbest[improved] = positions[improved]
            pbest_fitness[improved] = fitness[improved]

            source, target = select_migration(pbest, fitness)
            positions[target] = positions[source]


def mean_hamming_distances(pbest: np.ndarray) -> np.ndarray:
    """Mean Hamming distance from each row to the other rows (Eq. 18)."""

    different = pbest[:, None, :] != pbest[None, :, :]

    return different.sum(axis=(1, 2)) / (len(pbest) - 1)


def select_migration(
    pbest: np.ndarray,
    fitness: np.ndarray,
) -> tuple[int, int]:
    """
    Return (source, target): target takes the position of source.

    source is the particle with the best current fitness.
    """

    distances = mean_hamming_distances(pbest)
    order = np.argsort(fitness, kind="stable")

    if np.unique(distances).size <= 2:
        target = order[-1]
    else:
        target = np.argmin(distances)

    return int(order[0]), int(target)


def _evaluate_within_budget(evaluator, population: np.ndarray) -> np.ndarray:
    """Evaluate as many candidates as the budget allows; the rest get +inf."""

    fitness = np.full(len(population), np.inf)
    count = min(len(population), evaluator.remaining_fes)

    if count > 0:
        fitness[:count] = evaluator.evaluate(population[:count])

    return fitness
