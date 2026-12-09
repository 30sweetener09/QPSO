import numpy as np

from algorithms.base import Algorithm


class PSO(Algorithm):
    """
    Global Best Particle Swarm Optimization.

    This implementation minimizes a continuous objective function.
    """

    algorithm_name = "PSO"

    def __init__(
        self,
        population_size: int = 30,
        inertia_weight: float = 0.7,
        cognitive_coefficient: float = 1.5,
        social_coefficient: float = 1.5,
    ):
        super().__init__(
            population_size=population_size,
            inertia_weight=inertia_weight,
            cognitive_coefficient=cognitive_coefficient,
            social_coefficient=social_coefficient,
        )

        if population_size < 2:
            raise ValueError(
                "population_size must be at least 2."
            )

        if inertia_weight < 0:
            raise ValueError(
                "inertia_weight must be non-negative."
            )

        if cognitive_coefficient < 0:
            raise ValueError(
                "cognitive_coefficient must be non-negative."
            )

        if social_coefficient < 0:
            raise ValueError(
                "social_coefficient must be non-negative."
            )

        self.population_size = population_size
        self.inertia_weight = inertia_weight
        self.cognitive_coefficient = cognitive_coefficient
        self.social_coefficient = social_coefficient

    def optimize(
        self,
        evaluator,
        rng: np.random.Generator,
    ) -> None:
        dimension = evaluator.dimension
        max_fes = evaluator.max_fes

        if max_fes <= 0:
            raise ValueError("max_fes must be positive.")

        lower_bound = np.broadcast_to(
            np.asarray(evaluator.lower_bound, dtype=np.float64),
            (dimension,),
        )

        upper_bound = np.broadcast_to(
            np.asarray(evaluator.upper_bound, dtype=np.float64),
            (dimension,),
        )

        if np.any(lower_bound >= upper_bound):
            raise ValueError(
                "Each lower bound must be smaller "
                "than its corresponding upper bound."
            )

        population_size = min(
            self.population_size,
            max_fes,
        )

        # --------------------------------------------------
        # 1. Initialize particle positions and velocities
        # --------------------------------------------------

        positions = rng.uniform(
            lower_bound,
            upper_bound,
            size=(population_size, dimension),
        )

        velocity_limit = 0.1 * (
            upper_bound - lower_bound
        )

        velocities = rng.uniform(
            -velocity_limit,
            velocity_limit,
            size=(population_size, dimension),
        )

        # --------------------------------------------------
        # 2. Initialize personal best
        # --------------------------------------------------

        fitness = evaluator.evaluate(positions)

        personal_best_positions = positions.copy()
        personal_best_fitness = fitness.copy()

        # --------------------------------------------------
        # 3. Main PSO loop
        # --------------------------------------------------

        while evaluator.n_evaluations < max_fes:

            # Find the current global best.
            best_index = np.argmin(
                personal_best_fitness
            )

            global_best_position = (
                personal_best_positions[best_index].copy()
            )

            # Generate random coefficients.
            r1 = rng.random(
                size=(population_size, dimension)
            )

            r2 = rng.random(
                size=(population_size, dimension)
            )

            # Update velocities.
            velocities = (
                self.inertia_weight * velocities
                + self.cognitive_coefficient
                * r1
                * (
                    personal_best_positions
                    - positions
                )
                + self.social_coefficient
                * r2
                * (
                    global_best_position
                    - positions
                )
            )

            # Limit velocities.
            velocities = np.clip(
                velocities,
                -velocity_limit,
                velocity_limit,
            )

            # Update positions.
            positions = positions + velocities

            # Keep particles inside search bounds.
            positions = np.clip(
                positions,
                lower_bound,
                upper_bound,
            )

            # Determine how many evaluations remain.
            remaining_fes = (
                max_fes - evaluator.n_evaluations
            )

            batch_size = min(
                population_size,
                remaining_fes,
            )

            # Evaluate only the allowed batch.
            new_fitness = evaluator.evaluate(
                positions[:batch_size]
            )

            # Update fitness for evaluated particles.
            fitness[:batch_size] = new_fitness

            # Update personal best for evaluated particles.
            improved = (
                new_fitness
                < personal_best_fitness[:batch_size]
            )

            improved_indices = np.flatnonzero(improved)

            personal_best_positions[improved_indices] = (
                positions[improved_indices]
            )

            personal_best_fitness[improved_indices] = (
                new_fitness[improved_indices]
            )