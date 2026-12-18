import numpy as np
import pytest

from algorithms.registry import AlgorithmRegistry
from algorithms.scqpso import (
    SCQPSO,
    contraction_factors,
    first_primes,
    halton_points,
    mutate_out_of_bounds,
    random_gbest,
    swarm_diversity,
)
from evaluation.tracking.budget import BudgetEvaluator


class RecordingSphere:
    """Sphere function that records every evaluated batch."""

    dimension = 5
    lower_bound = -5.0
    upper_bound = 5.0
    optimum = 0.0

    def __init__(self):
        self.batches = []

    def evaluate(self, population):
        population = np.asarray(population)
        self.batches.append(population.copy())

        return np.sum(population**2, axis=1)


def run_scqpso(seed, max_fes=1000, algorithm=None):
    benchmark = RecordingSphere()

    evaluator = BudgetEvaluator(
        benchmark=benchmark,
        max_fes=max_fes,
    )

    if algorithm is None:
        algorithm = SCQPSO()

    algorithm.optimize(
        evaluator,
        np.random.default_rng(seed),
    )

    return evaluator, benchmark


def test_scqpso_default_config():
    algorithm = SCQPSO()

    assert algorithm.algorithm_name == "SCQPSO"
    assert algorithm.config == {
        "population_size": 100,
        "beta_max": 0.9,
        "beta_min": 0.4,
        "diversity_threshold": 0.001,
    }


@pytest.mark.parametrize(
    "config",
    [
        {"population_size": 3},
        {"beta_min": 0},
        {"beta_max": 0.3, "beta_min": 0.4},
        {"diversity_threshold": -1},
    ],
)
def test_scqpso_rejects_invalid_config(config):
    with pytest.raises(ValueError):
        SCQPSO(**config)


@pytest.mark.parametrize(
    "max_fes",
    [1, 99, 100, 101, 250, 1000],
)
def test_scqpso_uses_exact_fes_budget(max_fes):
    evaluator, _ = run_scqpso(seed=42, max_fes=max_fes)

    assert evaluator.n_evaluations == max_fes


def test_scqpso_respects_bounds():
    _, benchmark = run_scqpso(seed=42, max_fes=3000)
    evaluated = np.vstack(benchmark.batches)

    assert evaluated.min() >= -5.0
    assert evaluated.max() <= 5.0


def test_scqpso_is_reproducible():
    first, _ = run_scqpso(seed=42)
    second, _ = run_scqpso(seed=42)
    other, _ = run_scqpso(seed=43)

    np.testing.assert_array_equal(
        first.best_solution,
        second.best_solution,
    )

    assert first.best_fitness != other.best_fitness


def test_scqpso_instance_keeps_no_run_state():
    algorithm = SCQPSO()

    first, _ = run_scqpso(seed=7, algorithm=algorithm)
    second, _ = run_scqpso(seed=7, algorithm=algorithm)

    assert first.best_fitness == second.best_fitness


def test_scqpso_optimizes_sphere():
    evaluator, _ = run_scqpso(seed=42, max_fes=10000)

    assert evaluator.best_fitness < 1e-4


def test_scqpso_is_registered():
    assert AlgorithmRegistry.get("SCQPSO") is SCQPSO
    assert isinstance(AlgorithmRegistry.create("SCQPSO".lower()), SCQPSO)


def test_first_primes():
    assert first_primes(6) == [2, 3, 5, 7, 11, 13]


def test_halton_points_match_hand_computed_values():
    # K = 2, 3, 4 in base 2 and in base 3 (Eq. 4).
    np.testing.assert_allclose(
        halton_points(3, 2),
        [
            [1 / 4, 2 / 3],
            [3 / 4, 1 / 9],
            [1 / 8, 4 / 9],
        ],
    )


def test_scqpso_first_batch_is_the_halton_sequence():
    _, benchmark = run_scqpso(seed=42)

    np.testing.assert_allclose(
        benchmark.batches[0],
        -5.0 + 10.0 * halton_points(100, 5),
    )


def test_contraction_factors():
    assert contraction_factors(0.0, 0.9, 0.4) == pytest.approx((0.9, 0.9))
    # Eq. 6: 0.5 * 0.5 + 0.4; Eq. 7: 0.5 * 0.25 - 0.5 + 0.9.
    assert contraction_factors(0.5, 0.9, 0.4) == pytest.approx((0.65, 0.525))
    assert contraction_factors(1.0, 0.9, 0.4) == pytest.approx((0.4, 0.4))


def test_swarm_diversity():
    # Both particles are at distance 5 from the center (3, 4).
    positions = np.array([[0.0, 0.0], [6.0, 8.0]])

    assert swarm_diversity(positions) == pytest.approx(5.0)


def test_mutation_changes_only_coordinates_out_of_bounds():
    lower = np.array([-1.0, 10.0])
    upper = np.array([1.0, 20.0])
    positions = np.array([[0.5, 25.0], [-3.0, 15.0], [1.0, 10.0]])

    mutated = mutate_out_of_bounds(
        positions,
        lower,
        upper,
        np.random.default_rng(0),
    )

    assert mutated[0, 0] == 0.5
    assert mutated[1, 1] == 15.0
    np.testing.assert_array_equal(mutated[2], positions[2])
    assert 10.0 <= mutated[0, 1] <= 20.0
    assert -1.0 <= mutated[1, 0] <= 1.0


def test_random_gbest_stays_inside_symmetric_bounds():
    rng = np.random.default_rng(0)
    lower, upper = np.full(1000, -100.0), np.full(1000, 100.0)

    gbest = random_gbest(lower, upper, rng)

    assert gbest.min() >= -100.0
    assert gbest.max() <= 100.0
    assert len(np.unique(gbest)) == 1000


def test_low_diversity_replaces_gbest():
    # A huge threshold always triggers Eq. 12, which hurts convergence.
    normal, _ = run_scqpso(seed=42, max_fes=10000)
    disturbed, _ = run_scqpso(
        seed=42,
        max_fes=10000,
        algorithm=SCQPSO(diversity_threshold=1e9),
    )

    assert disturbed.best_fitness > normal.best_fitness