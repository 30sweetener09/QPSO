"""
QPSO driven by swarm cooperative evolution (SCQPSO).

Reference:
    X. Lu, G. He (2025). Enhanced QPSO driven by swarm cooperative
    evolution and its applications in portfolio optimization. Swarm and
    Evolutionary Computation, 94, 101872.
    https://doi.org/10.1016/j.swevo.2025.101872


Algorithm (as in the paper):
- The swarm starts from a Halton sequence (Eqs. 4-5) and is randomly
  split into two halves S1 and S2.
- S1 uses a linear beta_1 (Eq. 6) and S2 a quadratic beta_2 (Eq. 7),
  both from 0.9 to 0.4.
- Each half uses the mean best position of the other half (Eqs. 8-10).
  Both halves share one gbest.
- When the diversity of the swarm is below 0.001 (Eq. 11), gbest is
  replaced by a random point (Eq. 12).
- Coordinates outside the bounds are mutated (Eq. 13), not clipped.
- N = 100.

Interpretation:
- Eqs. 9-10 print the same u in the sign test and in ln(1 / u). That
  would make negative steps much longer than positive ones. Here the
  sign uses its own random number, as in the original QPSO. With the
  paper's protocol on CEC2017 this reproduces most means of Tables 3
  and 4, while the printed form does not.
- The Halton bases are the first D prime numbers.
- The random gbest of Eq. 12 is used for one iteration and is not
  evaluated; the next iteration selects the best personal best again
  ("joint recommendation" in Section 3.2).
- gbest is updated once per iteration, as in Section 3.2, and not
  after every particle, as in Algorithm 1.

Team conventions:
- t / T_max is replaced by consumed FES (n_evaluations / max_fes).
- If a batch would exceed the remaining FES budget, only its first
  candidates are evaluated and the rest are treated as +inf.
"""

import numpy as np

from algorithms.base import Algorithm


class SCQPSO(Algorithm):
    """QPSO driven by swarm cooperative evolution."""

    algorithm_name = "SCQPSO"

    def __init__(
        self,
        population_size: int = 100,
        beta_max: float = 0.9,
        beta_min: float = 0.4,
        diversity_threshold: float = 0.001,
    ):
        super().__init__(
            population_size=population_size,
            beta_max=beta_max,
            beta_min=beta_min,
            diversity_threshold=diversity_threshold,
        )

        if population_size < 4:
            raise ValueError("population_size must be at least 4.")

        if beta_min <= 0:
            raise ValueError("beta_min must be positive.")

        if beta_max < beta_min:
            raise ValueError("beta_max must be >= beta_min.")

        if diversity_threshold < 0:
            raise ValueError("diversity_threshold must be non-negative.")

        self.population_size = population_size
        self.beta_max = beta_max
        self.beta_min = beta_min
        self.diversity_threshold = diversity_threshold

    def optimize(self, evaluator, rng: np.random.Generator) -> None:
        dimension = evaluator.dimension
        lower = np.broadcast_to(evaluator.lower_bound, (dimension,))
        upper = np.broadcast_to(evaluator.upper_bound, (dimension,))
        n = self.population_size
        shape = (n, dimension)

        # Step 1: Halton initialization (Eqs. 4-5).
        positions = lower + halton_points(n, dimension) * (upper - lower)
        fitness = _evaluate_within_budget(evaluator, positions)

        pbest = positions.copy()
        pbest_fitness = fitness.copy()

        # Step 2: random partition into two halves, kept for the whole run.
        in_first = np.zeros(n, dtype=bool)
        in_first[rng.permutation(n)[: n // 2]] = True

        while evaluator.remaining_fes > 0:
            progress = evaluator.n_evaluations / evaluator.max_fes

            # Step 3: joint recommendation, or a random gbest when the
            # swarm has lost its diversity (Eqs. 11-12).
            if swarm_diversity(positions) < self.diversity_threshold:
                gbest = random_gbest(lower, upper, rng)
            else:
                gbest = pbest[np.argmin(pbest_fitness)]

            # Step 4: each half has its own beta and uses the mean best
            # position of the other half (Eqs. 6-8).
            beta_1, beta_2 = contraction_factors(
                progress,
                self.beta_max,
                self.beta_min,
            )
            beta = np.where(in_first, beta_1, beta_2)[:, None]
            mbest = np.where(
                in_first[:, None],
                pbest[~in_first].mean(axis=0),
                pbest[in_first].mean(axis=0),
            )

            # Step 5: position update (Eqs. 9-10).
            phi = rng.random(shape)
            attractors = phi * pbest + (1.0 - phi) * gbest
            # 1 - random() lies in (0, 1], so the logarithm is finite.
            u = 1.0 - rng.random(shape)
            signs = np.where(rng.random(shape) > 0.5, 1.0, -1.0)

            positions = (
                attractors
                + signs * beta * np.abs(mbest - positions) * -np.log(u)
            )
            positions = mutate_out_of_bounds(positions, lower, upper, rng)

            # Step 6: evaluation and personal bests.
            fitness = _evaluate_within_budget(evaluator, positions)

            improved = fitness < pbest_fitness
            pbest[improved] = positions[improved]
            pbest_fitness[improved] = fitness[improved]


def halton_points(n: int, dimension: int) -> np.ndarray:
    """
    Return n Halton points in (0, 1)^dimension (Eq. 4).

    Particle i = 1, ..., n uses the integer K = i + 1, and dimension j
    uses the j-th prime number as its base.
    """

    points = np.empty((n, dimension))

    for j, base in enumerate(first_primes(dimension)):
        remaining = np.arange(2, n + 2)
        values = np.zeros(n)
        scale = 1.0 / base

        while np.any(remaining > 0):
            values += scale * (remaining % base)
            remaining = remaining // base
            scale /= base

        points[:, j] = values

    return points


def first_primes(count: int) -> list[int]:
    """Return the first count prime numbers."""

    primes: list[int] = []
    candidate = 2

    while len(primes) < count:
        if all(candidate % prime for prime in primes):
            primes.append(candidate)

        candidate += 1

    return primes


def contraction_factors(
    progress: float,
    beta_max: float,
    beta_min: float,
) -> tuple[float, float]:
    """Return the linear beta_1 (Eq. 6) and non-linear beta_2 (Eq. 7)."""

    width = beta_max - beta_min

    beta_1 = width * (1.0 - progress) + beta_min
    beta_2 = width * progress**2 - width * 2.0 * progress + beta_max

    return beta_1, beta_2


def swarm_diversity(positions: np.ndarray) -> float:
    """Mean distance of the particles from their center (Eq. 11)."""

    offsets = positions - positions.mean(axis=0)

    return float(np.mean(np.linalg.norm(offsets, axis=1)))


def random_gbest(
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return the replacement of gbest used at low diversity (Eq. 12)."""

    first = rng.random(len(lower))
    second = rng.random(len(lower))

    return first * (upper - second * (upper - lower))


def mutate_out_of_bounds(
    positions: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Replace every coordinate that is out of bounds (Eq. 13)."""

    # 1 - random() lies in (0, 1], which avoids a division by zero.
    delta = np.mod(1.0 / (1.0 - rng.random(positions.shape)), 1.0)

    mutated = np.where(
        positions < lower,
        delta * upper + (1.0 - delta) * lower,
        positions,
    )

    return np.where(
        positions > upper,
        delta * lower + (1.0 - delta) * upper,
        mutated,
    )


def _evaluate_within_budget(evaluator, population: np.ndarray) -> np.ndarray:
    """Evaluate as many candidates as the budget allows; the rest get +inf."""

    fitness = np.full(len(population), np.inf)
    count = min(len(population), evaluator.remaining_fes)

    if count > 0:
        fitness[:count] = evaluator.evaluate(population[:count])

    return fitness