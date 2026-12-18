"""
Success-History based Adaptive Differential Evolution (SHADE).

Reference:
    R. Tanabe, A. Fukunaga (2013). Success-history based parameter
    adaptation for differential evolution. IEEE Congress on
    Evolutionary Computation, pp. 71-78.

Algorithm (original 2013 version):
- Mutation current-to-pbest/1 with an external archive, and binomial
  crossover. Each individual draws its own p from U(2 / N, 0.2).
- F ~ Cauchy(M_F[r], 0.1), drawn again while F <= 0 and cut to 1.
  CR ~ N(M_CR[r], 0.1), clipped to [0, 1]. r is a random memory slot.
- One memory slot is updated per successful generation, weighted by the
  fitness improvement: Lehmer mean for F, arithmetic mean for CR.
- The trial replaces its parent when f(trial) <= f(parent); the parent
  enters the archive only when f(trial) < f(parent).
- N = 100, H = 100, archive size N, memories start at 0.5.
- A coordinate outside the bounds is set halfway between the bound and
  the parent.

Team conventions:
- If a batch would exceed the remaining FES budget, only its first
  candidates are evaluated and the rest are treated as +inf.

The helper functions below are also used by algorithms/lshade.py.
"""

import numpy as np

from algorithms.base import Algorithm


class SHADE(Algorithm):
    """Success-History based Adaptive Differential Evolution."""

    algorithm_name = "SHADE"

    def __init__(
        self,
        population_size: int = 100,
        memory_size: int = 100,
        p_max: float = 0.2,
        archive_rate: float = 1.0,
    ):
        super().__init__(
            population_size=population_size,
            memory_size=memory_size,
            p_max=p_max,
            archive_rate=archive_rate,
        )

        if population_size < 4:
            raise ValueError("population_size must be at least 4.")

        if memory_size < 1:
            raise ValueError("memory_size must be at least 1.")

        if not 0.0 < p_max <= 1.0:
            raise ValueError("p_max must be in (0, 1].")

        if archive_rate < 0:
            raise ValueError("archive_rate must be non-negative.")

        self.population_size = population_size
        self.memory_size = memory_size
        self.p_max = p_max
        self.archive_rate = archive_rate

    def optimize(self, evaluator, rng: np.random.Generator) -> None:
        dimension = evaluator.dimension
        lower = np.broadcast_to(evaluator.lower_bound, (dimension,))
        upper = np.broadcast_to(evaluator.upper_bound, (dimension,))
        n = self.population_size
        archive_size = round(self.archive_rate * n)

        population = rng.uniform(lower, upper, (n, dimension))
        fitness = evaluate_within_budget(evaluator, population)

        archive = np.empty((0, dimension))
        memory_f = np.full(self.memory_size, 0.5)
        memory_cr = np.full(self.memory_size, 0.5)
        slot = 0

        while evaluator.remaining_fes > 0:
            r = rng.integers(0, self.memory_size, n)
            cr = np.clip(rng.normal(memory_cr[r], 0.1), 0.0, 1.0)
            f = sample_scaling_factors(memory_f[r], rng)

            p_min = min(2.0 / n, self.p_max)
            p = rng.uniform(p_min, self.p_max, n)
            n_best = np.maximum(np.rint(p * n).astype(int), 2)

            trials = current_to_pbest_trials(
                population, fitness, archive, f, cr, n_best,
                lower, upper, rng,
            )
            trial_fitness = evaluate_within_budget(evaluator, trials)

            success = trial_fitness < fitness

            if success.any():
                archive = np.vstack([archive, population[success]])
                improvement = fitness[success] - trial_fitness[success]
                weights = improvement / improvement.sum()

                memory_f[slot] = weighted_lehmer_mean(f[success], weights)
                memory_cr[slot] = np.sum(weights * cr[success])
                slot = (slot + 1) % self.memory_size

            accepted = trial_fitness <= fitness
            # An unevaluated trial (+inf) never replaces its parent.
            accepted &= np.isfinite(trial_fitness)
            population[accepted] = trials[accepted]
            fitness[accepted] = trial_fitness[accepted]

            archive = trim_archive(archive, archive_size, rng)


def sample_scaling_factors(
    locations: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw F ~ Cauchy(location, 0.1) until F > 0, then cut it to 1."""

    f = locations + 0.1 * rng.standard_cauchy(len(locations))

    while np.any(f <= 0):
        bad = f <= 0
        f[bad] = locations[bad] + 0.1 * rng.standard_cauchy(int(bad.sum()))

    return np.minimum(f, 1.0)


def current_to_pbest_trials(
    population: np.ndarray,
    fitness: np.ndarray,
    archive: np.ndarray,
    f: np.ndarray,
    cr: np.ndarray,
    n_best,
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Build one trial per individual: current-to-pbest/1 and binomial
    crossover. pbest is one of the n_best best individuals; n_best is an
    integer or one integer per individual.
    """

    n, dimension = population.shape
    own = np.arange(n)

    pbest = population[np.argsort(fitness)[rng.integers(0, n_best, n)]]
    r1 = random_indices(n, n, [own], rng)
    union = np.vstack([population, archive])
    r2 = random_indices(n, len(union), [own, r1], rng)

    f = f[:, None]
    mutants = (
        population
        + f * (pbest - population)
        + f * (population[r1] - union[r2])
    )
    mutants = np.where(mutants < lower, (population + lower) / 2, mutants)
    mutants = np.where(mutants > upper, (population + upper) / 2, mutants)

    crossed = rng.random((n, dimension)) < cr[:, None]
    crossed[own, rng.integers(0, dimension, n)] = True

    return np.where(crossed, mutants, population)


def random_indices(
    n: int,
    size: int,
    exclude: list[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw n indices in [0, size), each different from its exclusions."""

    indices = rng.integers(0, size, n)

    while True:
        clash = np.any([indices == other for other in exclude], axis=0)

        if not clash.any():
            return indices

        indices[clash] = rng.integers(0, size, int(clash.sum()))


def weighted_lehmer_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Return sum(w * v^2) / sum(w * v)."""

    return float(np.sum(weights * values**2) / np.sum(weights * values))


def trim_archive(
    archive: np.ndarray,
    max_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Remove random members until the archive has at most max_size."""

    if len(archive) <= max_size:
        return archive

    return archive[rng.choice(len(archive), max_size, replace=False)]


def evaluate_within_budget(evaluator, population: np.ndarray) -> np.ndarray:
    """Evaluate as many candidates as the budget allows; the rest get +inf."""

    fitness = np.full(len(population), np.inf)
    count = min(len(population), evaluator.remaining_fes)

    if count > 0:
        fitness[:count] = evaluator.evaluate(population[:count])

    return fitness