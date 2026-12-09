"""
Dynamic Multi-Swarm Particle Swarm Optimizer (DMS-PSO).

Reference:
    J. J. Liang, P. N. Suganthan (2005). Dynamic multi-swarm particle
    swarm optimizer. Proceedings of the IEEE Swarm Intelligence
    Symposium, pp. 124-129.

Algorithm (as in the paper):
- The swarm is split into many small sub-swarms (10 sub-swarms of
  3 particles). Each particle learns from its own personal best and
  from the best personal best of its sub-swarm (lbest).
- Every R = 5 generations the sub-swarms are regrouped at random.
- In the last 10% of the budget the whole swarm works as one swarm
  guided by the global best, to refine the solution.
- w = 0.729, c1 = c2 = 1.49445, and velocities are clamped to
  0.2 * (upper - lower).

Team conventions:
- The final global phase is triggered by consumed FES
  (n_evaluations / max_fes), not by the generation count.
- Positions are clipped to the bounds, and the velocity of every
  clipped coordinate is set to 0.
- If a batch would exceed the remaining FES budget, only its first
  candidates are evaluated and the rest are treated as +inf.
- The meeting notes mention "3-5 sub-swarms"; this implementation
  follows the paper (many sub-swarms of 3 particles).
"""

import numpy as np

from algorithms.base import Algorithm


class DMSPSO(Algorithm):
    """Dynamic Multi-Swarm Particle Swarm Optimizer."""

    algorithm_name = "DMS-PSO"

    def __init__(
        self,
        n_subswarms: int = 10,
        subswarm_size: int = 3,
        regroup_period: int = 5,
        inertia_weight: float = 0.729,
        cognitive_coefficient: float = 1.49445,
        social_coefficient: float = 1.49445,
        velocity_limit_fraction: float = 0.2,
        global_phase_fraction: float = 0.1,
    ):
        super().__init__(
            n_subswarms=n_subswarms,
            subswarm_size=subswarm_size,
            regroup_period=regroup_period,
            inertia_weight=inertia_weight,
            cognitive_coefficient=cognitive_coefficient,
            social_coefficient=social_coefficient,
            velocity_limit_fraction=velocity_limit_fraction,
            global_phase_fraction=global_phase_fraction,
        )

        if n_subswarms < 1:
            raise ValueError("n_subswarms must be at least 1.")

        if subswarm_size < 1:
            raise ValueError("subswarm_size must be at least 1.")

        if regroup_period < 1:
            raise ValueError("regroup_period must be at least 1.")

        if inertia_weight < 0:
            raise ValueError("inertia_weight must be non-negative.")

        if cognitive_coefficient < 0 or social_coefficient < 0:
            raise ValueError(
                "Acceleration coefficients must be non-negative."
            )

        if velocity_limit_fraction <= 0:
            raise ValueError("velocity_limit_fraction must be positive.")

        if not 0.0 <= global_phase_fraction <= 1.0:
            raise ValueError(
                "global_phase_fraction must be in [0, 1]."
            )

        self.n_subswarms = n_subswarms
        self.subswarm_size = subswarm_size
        self.regroup_period = regroup_period
        self.inertia_weight = inertia_weight
        self.cognitive_coefficient = cognitive_coefficient
        self.social_coefficient = social_coefficient
        self.velocity_limit_fraction = velocity_limit_fraction
        self.global_phase_fraction = global_phase_fraction

    @property
    def population_size(self) -> int:
        return self.n_subswarms * self.subswarm_size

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

        m = self.n_subswarms
        s = self.subswarm_size
        n = m * s

        velocity_limit = self.velocity_limit_fraction * (upper - lower)

        positions = rng.uniform(lower, upper, (n, dimension))
        velocities = rng.uniform(
            -velocity_limit,
            velocity_limit,
            (n, dimension),
        )

        pbest_positions = positions.copy()
        pbest_fitness = _evaluate_within_budget(evaluator, positions)

        # Row j lists the particle indices of sub-swarm j.
        groups = rng.permutation(n).reshape(m, s)
        generation = 0

        while evaluator.remaining_fes > 0:
            progress = min(evaluator.n_evaluations / evaluator.max_fes, 1.0)

            if progress >= 1.0 - self.global_phase_fraction:
                # Final phase: one swarm guided by the global best.
                guides = np.broadcast_to(
                    pbest_positions[np.argmin(pbest_fitness)],
                    (n, dimension),
                )
            else:
                if generation > 0 and generation % self.regroup_period == 0:
                    groups = rng.permutation(n).reshape(m, s)

                # Best personal best of each sub-swarm.
                best_in_group = groups[
                    np.arange(m),
                    np.argmin(pbest_fitness[groups], axis=1),
                ]

                lbest_owner = np.empty(n, dtype=int)
                lbest_owner[groups.ravel()] = np.repeat(best_in_group, s)
                guides = pbest_positions[lbest_owner]

            r1 = rng.random((n, dimension))
            r2 = rng.random((n, dimension))

            velocities = np.clip(
                self.inertia_weight * velocities
                + self.cognitive_coefficient
                * r1
                * (pbest_positions - positions)
                + self.social_coefficient * r2 * (guides - positions),
                -velocity_limit,
                velocity_limit,
            )

            moved = positions + velocities
            positions = np.clip(moved, lower, upper)

            # Stop clipped coordinates from pushing against the bound.
            velocities[positions != moved] = 0.0

            fitness = _evaluate_within_budget(evaluator, positions)

            improved = fitness < pbest_fitness
            pbest_positions[improved] = positions[improved]
            pbest_fitness[improved] = fitness[improved]

            generation += 1


def _evaluate_within_budget(evaluator, population: np.ndarray) -> np.ndarray:
    """Evaluate as many candidates as the budget allows; the rest get +inf."""

    fitness = np.full(len(population), np.inf)
    count = min(len(population), evaluator.remaining_fes)

    if count > 0:
        fitness[:count] = evaluator.evaluate(population[:count])

    return fitness
