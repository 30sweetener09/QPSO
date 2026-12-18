"""
SHADE with Linear Population Size Reduction (L-SHADE).

Reference:
    R. Tanabe, A. Fukunaga (2014). Improving the search performance of
    SHADE using linear population size reduction. IEEE Congress on
    Evolutionary Computation, pp. 1658-1665.

Differences from algorithms/shade.py (both follow their papers):
- The population shrinks linearly with consumed FES from
  N_init = round(18 D) to N_min = 4; the worst individuals are removed.
- The archive holds at most round(2.6 N) members and shrinks with N.
- p is fixed at 0.11 and the memory has H = 6 slots.
- Both memories use the weighted Lehmer mean. Once every successful CR
  of a generation is 0, the memory slot gets a terminal value and
  always yields CR = 0 afterwards.

Team conventions:
- If a batch would exceed the remaining FES budget, only its first
  candidates are evaluated and the rest are treated as +inf.
"""

import numpy as np

from algorithms.base import Algorithm
from algorithms.shade import (
    current_to_pbest_trials,
    evaluate_within_budget,
    sample_scaling_factors,
    trim_archive,
    weighted_lehmer_mean,
)

TERMINAL = -1.0


class LSHADE(Algorithm):
    """SHADE with Linear Population Size Reduction."""

    algorithm_name = "LSHADE"

    def __init__(
        self,
        initial_population_rate: float = 18,
        min_population_size: int = 4,
        memory_size: int = 6,
        p_best: float = 0.11,
        archive_rate: float = 2.6,
    ):
        super().__init__(
            initial_population_rate=initial_population_rate,
            min_population_size=min_population_size,
            memory_size=memory_size,
            p_best=p_best,
            archive_rate=archive_rate,
        )

        if min_population_size < 4:
            raise ValueError("min_population_size must be at least 4.")

        if initial_population_rate <= 0:
            raise ValueError("initial_population_rate must be positive.")

        if memory_size < 1:
            raise ValueError("memory_size must be at least 1.")

        if not 0.0 < p_best <= 1.0:
            raise ValueError("p_best must be in (0, 1].")

        if archive_rate < 0:
            raise ValueError("archive_rate must be non-negative.")

        self.initial_population_rate = initial_population_rate
        self.min_population_size = min_population_size
        self.memory_size = memory_size
        self.p_best = p_best
        self.archive_rate = archive_rate

    def optimize(self, evaluator, rng: np.random.Generator) -> None:
        dimension = evaluator.dimension
        lower = np.broadcast_to(evaluator.lower_bound, (dimension,))
        upper = np.broadcast_to(evaluator.upper_bound, (dimension,))
        n_min = self.min_population_size
        n_init = max(round(self.initial_population_rate * dimension), n_min)

        population = rng.uniform(lower, upper, (n_init, dimension))
        fitness = evaluate_within_budget(evaluator, population)

        archive = np.empty((0, dimension))
        memory_f = np.full(self.memory_size, 0.5)
        memory_cr = np.full(self.memory_size, 0.5)
        slot = 0

        while evaluator.remaining_fes > 0:
            n = len(population)

            r = rng.integers(0, self.memory_size, n)
            cr = np.clip(rng.normal(memory_cr[r], 0.1), 0.0, 1.0)
            cr[memory_cr[r] == TERMINAL] = 0.0
            f = sample_scaling_factors(memory_f[r], rng)

            trials = current_to_pbest_trials(
                population, fitness, archive, f, cr,
                max(round(self.p_best * n), 2),
                lower, upper, rng,
            )
            trial_fitness = evaluate_within_budget(evaluator, trials)

            success = trial_fitness < fitness

            if success.any():
                archive = np.vstack([archive, population[success]])
                improvement = fitness[success] - trial_fitness[success]
                weights = improvement / improvement.sum()

                memory_f[slot] = weighted_lehmer_mean(f[success], weights)
                memory_cr[slot] = updated_cr_memory(
                    memory_cr[slot],
                    cr[success],
                    weights,
                )
                slot = (slot + 1) % self.memory_size

            accepted = trial_fitness <= fitness
            # An unevaluated trial (+inf) never replaces its parent.
            accepted &= np.isfinite(trial_fitness)
            population[accepted] = trials[accepted]
            fitness[accepted] = trial_fitness[accepted]

            n_next = reduced_population_size(
                n_init,
                n_min,
                evaluator.n_evaluations,
                evaluator.max_fes,
            )

            if n_next < n:
                keep = np.argsort(fitness)[:n_next]
                population, fitness = population[keep], fitness[keep]

            archive = trim_archive(
                archive,
                round(self.archive_rate * len(population)),
                rng,
            )


def reduced_population_size(
    n_init: int,
    n_min: int,
    n_evaluations: int,
    max_fes: int,
) -> int:
    """Linear population size reduction (Eq. 10)."""

    return round((n_min - n_init) / max_fes * n_evaluations + n_init)


def updated_cr_memory(
    current: float,
    successful_cr: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Return the new M_CR value, or TERMINAL once CR has collapsed to 0."""

    if current == TERMINAL or successful_cr.max() == 0:
        return TERMINAL

    return weighted_lehmer_mean(successful_cr, weights)