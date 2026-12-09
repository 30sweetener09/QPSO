import numpy as np

from algorithms.base import Algorithm


class QPSO(Algorithm):
    """Basic Quantum-behaved Particle Swarm Optimization."""

    algorithm_name = "QPSO"

    def __init__(
        self,
        population_size: int = 30,
        beta_max: float = 1.0,
        beta_min: float = 0.5,
    ):
        super().__init__(
            population_size=population_size,
            beta_max=beta_max,
            beta_min=beta_min,
        )

        if population_size < 2:
            raise ValueError("population_size must be >= 2")

        if beta_max <= 0 or beta_min <= 0:
            raise ValueError("beta_max and beta_min must be positive")

        if beta_min > beta_max:
            raise ValueError("beta_min must be <= beta_max")

        self.population_size = population_size
        self.beta_max = beta_max
        self.beta_min = beta_min

    def optimize(self, evaluator, rng: np.random.Generator) -> None:
        dimension = evaluator.dimension

        lower = np.asarray(evaluator.lower_bound, dtype=float)
        upper = np.asarray(evaluator.upper_bound, dtype=float)

        lower = np.broadcast_to(lower, (dimension,))
        upper = np.broadcast_to(upper, (dimension,))

        if np.any(lower >= upper):
            raise ValueError("Every lower bound must be < upper bound")

        # Initialize population.
        population = rng.uniform(
            lower,
            upper,
            size=(self.population_size, dimension),
        )

        initial_size = min(
            self.population_size,
            evaluator.remaining_fes,
        )

        if initial_size == 0:
            return

        population = population[:initial_size]

        fitness = evaluator.evaluate(population)

        # Personal best.
        pbest_positions = population.copy()
        pbest_fitness = fitness.copy()

        # Global best.
        best_idx = np.argmin(pbest_fitness)
        gbest_position = pbest_positions[best_idx].copy()
        gbest_fitness = pbest_fitness[best_idx]

        while evaluator.remaining_fes > 0:

            # Mean best position.
            mbest = np.mean(pbest_positions, axis=0)

            # Progress based on consumed FES.
            progress = evaluator.n_evaluations / evaluator.max_fes
            progress = np.clip(progress, 0.0, 1.0)

            # Linear contraction-expansion coefficient.
            beta = (
                self.beta_max
                - (self.beta_max - self.beta_min) * progress
            )

            # Random local attractors.
            phi = rng.random((len(population), 1))

            local_attractors = (
                phi * pbest_positions
                + (1.0 - phi) * gbest_position
            )

            # Random movement.
            u = rng.random(population.shape)
            u = np.clip(u, np.finfo(float).tiny, 1.0)

            signs = rng.choice(
                np.array([-1.0, 1.0]),
                size=population.shape,
            )

            new_population = (
                local_attractors
                + signs
                * beta
                * np.abs(mbest - population)
                * np.log(1.0 / u)
            )

            # Enforce search-space boundaries.
            new_population = np.clip(
                new_population,
                lower,
                upper,
            )

            # Avoid exceeding the FES budget.
            batch_size = min(
                len(new_population),
                evaluator.remaining_fes,
            )

            new_population = new_population[:batch_size]

            new_fitness = evaluator.evaluate(new_population)

            # Update personal best.
            improved = new_fitness < pbest_fitness[:batch_size]
            
            improved_indices = np.flatnonzero(improved)

            pbest_positions[improved_indices] = new_population[improved_indices]

            pbest_fitness[:batch_size] = np.where(
                improved,
                new_fitness,
                pbest_fitness[:batch_size],
            )

            # Update global best.
            best_idx = np.argmin(pbest_fitness)

            if pbest_fitness[best_idx] < gbest_fitness:
                gbest_fitness = pbest_fitness[best_idx]
                gbest_position = pbest_positions[best_idx].copy()

            # The next iteration uses the updated population.
            population = new_population

            # If the final batch was partial, the budget is exhausted.
            if evaluator.remaining_fes == 0:
                break
