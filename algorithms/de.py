
import numpy as np

from algorithms.base import Algorithm


class DE(Algorithm):
    """
    Differential Evolution: DE/rand/1/bin.

    This implementation minimizes a continuous objective function.
    """

    algorithm_name = "DE"

    def __init__(
        self,
        population_size: int = 30,
        mutation_factor: float = 0.5,
        crossover_rate: float = 0.9,
    ):
        super().__init__(
            population_size=population_size,
            mutation_factor=mutation_factor,
            crossover_rate=crossover_rate,
        )

        if (
            not isinstance(population_size, (int, np.integer))
            or isinstance(population_size, (bool, np.bool_))
            or population_size < 4
        ):
            raise ValueError("population_size must be an integer >= 4.")

        if (
            not np.isfinite(mutation_factor)
            or not 0.0 < mutation_factor <= 2.0
        ):
            raise ValueError("mutation_factor must be in (0, 2].")

        if (
            not np.isfinite(crossover_rate)
            or not 0.0 <= crossover_rate <= 1.0
        ):
            raise ValueError("crossover_rate must be in [0, 1].")

        self.population_size = int(population_size)
        self.mutation_factor = float(mutation_factor)
        self.crossover_rate = float(crossover_rate)

    def optimize(
        self,
        evaluator,
        rng: np.random.Generator,
    ) -> None:
        dimension = evaluator.dimension
        max_fes = evaluator.max_fes

        if max_fes < 4:
            raise ValueError(
                "DE/rand/1/bin requires max_fes >= 4 "
                "to initialize its minimum population."
            )

        lower_bound = np.broadcast_to(
            np.asarray(evaluator.lower_bound, dtype=np.float64),
            (dimension,),
        )

        upper_bound = np.broadcast_to(
            np.asarray(evaluator.upper_bound, dtype=np.float64),
            (dimension,),
        )

        if (
            not np.all(np.isfinite(lower_bound))
            or not np.all(np.isfinite(upper_bound))
            or np.any(lower_bound >= upper_bound)
        ):
            raise ValueError("Invalid search bounds.")

        population_size = min(self.population_size, max_fes)

        if population_size < 4:
            raise ValueError(
                "DE/rand/1/bin requires at least 4 individuals."
            )

        # 1. Initialize population.
        population = rng.uniform(
            lower_bound,
            upper_bound,
            size=(population_size, dimension),
        )

        fitness = evaluator.evaluate(population)

        # 2. Main DE loop.
        while evaluator.n_evaluations < max_fes:
            remaining_fes = max_fes - evaluator.n_evaluations
            batch_size = min(population_size, remaining_fes)

            trial_population = np.empty(
                (batch_size, dimension),
                dtype=np.float64,
            )

            # Generate one trial vector for each selected target.
            for i in range(batch_size):
                # Select three distinct indices, excluding target i.
                candidates = np.concatenate(
                    (
                        np.arange(i),
                        np.arange(i + 1, population_size),
                    )
                )

                r1, r2, r3 = rng.choice(
                    candidates,
                    size=3,
                    replace=False,
                )

                # DE/rand/1 mutation.
                mutant = (
                    population[r1]
                    + self.mutation_factor
                    * (population[r2] - population[r3])
                )

                # Boundary handling.
                mutant = np.clip(
                    mutant,
                    lower_bound,
                    upper_bound,
                )

                # Binomial crossover.
                crossover_mask = (
                    rng.random(dimension) < self.crossover_rate
                )

                # Ensure at least one dimension comes from mutant.
                forced_dimension = rng.integers(dimension)
                crossover_mask[forced_dimension] = True

                trial = np.where(
                    crossover_mask,
                    mutant,
                    population[i],
                )

                trial_population[i] = trial

            # 3. Evaluate trials within remaining FES.
            trial_fitness = evaluator.evaluate(trial_population)

            # 4. Greedy selection.
            improved = trial_fitness <= fitness[:batch_size]

            population[:batch_size][improved] = (
                trial_population[improved]
            )

            fitness[:batch_size][improved] = (
                trial_fitness[improved]
            )
