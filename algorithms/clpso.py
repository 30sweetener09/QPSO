"""
Comprehensive Learning Particle Swarm Optimizer (CLPSO).

Reference:
    J. J. Liang, A. K. Qin, P. N. Suganthan, S. Baskar (2006).
    Comprehensive learning particle swarm optimizer for global
    optimization of multimodal functions. IEEE Transactions on
    Evolutionary Computation, 10(3), 281-295.

Algorithm (as in the paper):
- Each dimension d of particle i learns from the personal best of
  another particle, chosen by a two-particle tournament, with
  probability Pc_i = 0.05 + 0.45 * (exp(10 (i - 1) / (ps - 1)) - 1)
  / (exp(10) - 1). Otherwise it learns from its own personal best.
  If every dimension would learn from itself, one random dimension
  learns from another particle instead.
- A particle's exemplar is rebuilt when its personal best has not
  improved for m = 7 generations (refresh_gap).
- Inertia weight decreases linearly from 0.9 to 0.4, c = 1.49445,
  and velocities are clamped to 0.2 * (upper - lower).
- Particles outside the search range are not evaluated, and do not
  update their personal best, until they return to the range.
- Population size: the paper uses 10 for D = 10 and 40 for D = 30.
  population_size=None means 10 when D <= 10 and 40 otherwise.

Team conventions:
- The inertia weight follows consumed FES (n_evaluations / max_fes),
  not the generation count.
- If a batch would exceed the remaining FES budget, only its first
  candidates are evaluated and the rest are treated as +inf.
"""

import numpy as np

from algorithms.base import Algorithm


class CLPSO(Algorithm):
    """Comprehensive Learning Particle Swarm Optimizer."""

    algorithm_name = "CLPSO"

    def __init__(
        self,
        population_size: int | None = None,
        inertia_weight_start: float = 0.9,
        inertia_weight_end: float = 0.4,
        acceleration_coefficient: float = 1.49445,
        refresh_gap: int = 7,
        velocity_limit_fraction: float = 0.2,
    ):
        super().__init__(
            population_size=population_size,
            inertia_weight_start=inertia_weight_start,
            inertia_weight_end=inertia_weight_end,
            acceleration_coefficient=acceleration_coefficient,
            refresh_gap=refresh_gap,
            velocity_limit_fraction=velocity_limit_fraction,
        )

        if population_size is not None and population_size < 2:
            raise ValueError(
                "population_size must be None or at least 2."
            )

        if inertia_weight_start < 0 or inertia_weight_end < 0:
            raise ValueError("Inertia weights must be non-negative.")

        if acceleration_coefficient < 0:
            raise ValueError(
                "acceleration_coefficient must be non-negative."
            )

        if refresh_gap < 1:
            raise ValueError("refresh_gap must be at least 1.")

        if velocity_limit_fraction <= 0:
            raise ValueError("velocity_limit_fraction must be positive.")

        self.population_size = population_size
        self.inertia_weight_start = inertia_weight_start
        self.inertia_weight_end = inertia_weight_end
        self.acceleration_coefficient = acceleration_coefficient
        self.refresh_gap = refresh_gap
        self.velocity_limit_fraction = velocity_limit_fraction

    def resolve_population_size(self, dimension: int) -> int:
        """Return the swarm size used for a problem of this dimension."""

        if self.population_size is not None:
            return self.population_size

        return 10 if dimension <= 10 else 40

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

        n = self.resolve_population_size(dimension)

        # Learning probability Pc_i of each particle.
        index = np.arange(n)
        learning_probability = (
            0.05
            + 0.45 * (np.exp(10 * index / (n - 1)) - 1)
            / (np.exp(10) - 1)
        )

        velocity_limit = self.velocity_limit_fraction * (upper - lower)

        positions = rng.uniform(lower, upper, (n, dimension))
        velocities = rng.uniform(
            -velocity_limit,
            velocity_limit,
            (n, dimension),
        )

        pbest_positions = positions.copy()
        pbest_fitness = _evaluate_within_budget(evaluator, positions)

        # Generations since each personal best last improved.
        stagnation = np.zeros(n, dtype=int)

        exemplars = np.vstack(
            [
                _build_exemplar(
                    k,
                    pbest_fitness,
                    dimension,
                    learning_probability[k],
                    rng,
                )
                for k in range(n)
            ]
        )

        while evaluator.remaining_fes > 0:
            for k in np.flatnonzero(stagnation >= self.refresh_gap):
                exemplars[k] = _build_exemplar(
                    k,
                    pbest_fitness,
                    dimension,
                    learning_probability[k],
                    rng,
                )
                stagnation[k] = 0

            progress = min(evaluator.n_evaluations / evaluator.max_fes, 1.0)
            inertia_weight = (
                self.inertia_weight_start
                - (self.inertia_weight_start - self.inertia_weight_end)
                * progress
            )

            # Dimension d of particle i follows pbest[exemplars[i, d], d].
            guides = pbest_positions[exemplars, np.arange(dimension)]

            velocities = np.clip(
                inertia_weight * velocities
                + self.acceleration_coefficient
                * rng.random((n, dimension))
                * (guides - positions),
                -velocity_limit,
                velocity_limit,
            )
            positions = positions + velocities

            # Only particles inside the search range are evaluated.
            inside = np.all(
                (positions >= lower) & (positions <= upper),
                axis=1,
            )

            if not inside.any():
                continue

            inside_indices = np.flatnonzero(inside)
            fitness = _evaluate_within_budget(
                evaluator,
                positions[inside_indices],
            )

            improved = fitness < pbest_fitness[inside_indices]
            improved_indices = inside_indices[improved]

            pbest_positions[improved_indices] = positions[improved_indices]
            pbest_fitness[improved_indices] = fitness[improved]
            stagnation[improved_indices] = 0
            stagnation[inside_indices[~improved]] += 1


def _build_exemplar(
    particle: int,
    pbest_fitness: np.ndarray,
    dimension: int,
    learning_probability: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Choose, for each dimension, whose personal best the particle follows."""

    n = len(pbest_fitness)
    others = np.delete(np.arange(n), particle)

    learn_from_others = rng.random(dimension) < learning_probability
    exemplar = np.full(dimension, particle)

    if learn_from_others.any():
        # Two-particle tournament for each such dimension.
        pairs = rng.choice(others, (int(learn_from_others.sum()), 2))
        winners = np.where(
            pbest_fitness[pairs[:, 0]] <= pbest_fitness[pairs[:, 1]],
            pairs[:, 0],
            pairs[:, 1],
        )
        exemplar[learn_from_others] = winners

    if np.all(exemplar == particle):
        exemplar[rng.integers(dimension)] = rng.choice(others)

    return exemplar


def _evaluate_within_budget(evaluator, population: np.ndarray) -> np.ndarray:
    """Evaluate as many candidates as the budget allows; the rest get +inf."""

    fitness = np.full(len(population), np.inf)
    count = min(len(population), evaluator.remaining_fes)

    if count > 0:
        fitness[:count] = evaluator.evaluate(population[:count])

    return fitness
