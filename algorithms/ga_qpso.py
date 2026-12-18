"""
QPSO with Gaussian distributed local attractor point (GAQPSO).

Reference:
    J. Sun, W. Fang, V. Palade, X. Wu, W. Xu (2011). Quantum-behaved
    particle swarm optimization with Gaussian distributed local
    attractor point. Applied Mathematics and Computation, 218(7),
    3763-3775.

Algorithm (as in the paper):
- QPSO local attractor: p = phi * pbest + (1 - phi) * gbest, with phi
  drawn per particle and per dimension (Eq. 5).
- Gaussian local attractor: np ~ N(p, |mbest - pbest|) (Eq. 15).
- Position update: x = np +/- alpha * |mbest - x| * ln(1 / u) (Eq. 16).
- alpha decreases linearly from 1.0 to 0.5 (Eq. 14).

Interpretation:
- The paper writes Eq. 15 in vector form. Here the standard deviation
  is taken per dimension: |mbest_j - pbest_ij|.

Team conventions:
- alpha follows consumed FES (n_evaluations / max_fes), not the
  iteration count.
- New positions are clipped to the bounds.
- The default population size is 30, as for QPSO; the paper uses 20.
- If a batch would exceed the remaining FES budget, only its first
  candidates are evaluated and the rest are treated as +inf.
"""

import numpy as np

from algorithms.base import Algorithm


class GAQPSO(Algorithm):
    """QPSO with a Gaussian distributed local attractor point."""

    algorithm_name = "GAQPSO"

    def __init__(
        self,
        population_size: int = 30,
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

            # Local attractor of QPSO, then its Gaussian version.
            phi = rng.random(shape)
            attractors = phi * pbest + (1.0 - phi) * gbest
            attractors = gaussian_attractors(attractors, pbest, mbest, rng)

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


def gaussian_attractors(
    attractors: np.ndarray,
    pbest: np.ndarray,
    mbest: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample np ~ N(p, |mbest - pbest|) per dimension (Eq. 15)."""

    return rng.normal(attractors, np.abs(mbest - pbest))


def _evaluate_within_budget(evaluator, population: np.ndarray) -> np.ndarray:
    """Evaluate as many candidates as the budget allows; the rest get +inf."""

    fitness = np.full(len(population), np.inf)
    count = min(len(population), evaluator.remaining_fes)

    if count > 0:
        fitness[:count] = evaluator.evaluate(population[:count])

    return fitness