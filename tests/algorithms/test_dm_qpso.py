import numpy as np
import pytest

from algorithms.dm_qpso import (
    DMQPSO,
    mean_hamming_distances,
    select_migration,
)
from algorithms.registry import AlgorithmRegistry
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


def run_dm_qpso(seed, max_fes=1000, algorithm=None):
    benchmark = RecordingSphere()

    evaluator = BudgetEvaluator(
        benchmark=benchmark,
        max_fes=max_fes,
    )

    if algorithm is None:
        algorithm = DMQPSO()

    algorithm.optimize(
        evaluator,
        np.random.default_rng(seed),
    )

    return evaluator, benchmark


def test_dm_qpso_default_config():
    algorithm = DMQPSO()

    assert algorithm.algorithm_name == "DM-QPSO"
    assert algorithm.config == {
        "population_size": 40,
        "alpha_start": 1.0,
        "alpha_end": 0.5,
    }


@pytest.mark.parametrize(
    "config",
    [
        {"population_size": 1},
        {"alpha_end": 0},
        {"alpha_start": 0.4, "alpha_end": 0.5},
    ],
)
def test_dm_qpso_rejects_invalid_config(config):
    with pytest.raises(ValueError):
        DMQPSO(**config)


@pytest.mark.parametrize(
    "max_fes",
    [1, 39, 40, 41, 100, 1000],
)
def test_dm_qpso_uses_exact_fes_budget(max_fes):
    evaluator, _ = run_dm_qpso(seed=42, max_fes=max_fes)

    assert evaluator.n_evaluations == max_fes


def test_dm_qpso_respects_bounds():
    _, benchmark = run_dm_qpso(seed=42, max_fes=3000)
    evaluated = np.vstack(benchmark.batches)

    assert evaluated.min() >= -5.0
    assert evaluated.max() <= 5.0


def test_dm_qpso_is_reproducible():
    first, _ = run_dm_qpso(seed=42)
    second, _ = run_dm_qpso(seed=42)
    other, _ = run_dm_qpso(seed=43)

    np.testing.assert_array_equal(
        first.best_solution,
        second.best_solution,
    )

    assert first.best_fitness != other.best_fitness


def test_dm_qpso_instance_keeps_no_run_state():
    algorithm = DMQPSO()

    first, _ = run_dm_qpso(seed=7, algorithm=algorithm)
    second, _ = run_dm_qpso(seed=7, algorithm=algorithm)

    assert first.best_fitness == second.best_fitness


def test_dm_qpso_optimizes_sphere():
    evaluator, _ = run_dm_qpso(seed=42, max_fes=10000)

    assert evaluator.best_fitness < 1e-4


def test_dm_qpso_is_registered():
    assert AlgorithmRegistry.get("DM-QPSO") is DMQPSO
    assert isinstance(AlgorithmRegistry.create("DM-QPSO".lower()), DMQPSO)


def test_mean_hamming_distances_count_different_coordinates():
    pbest = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 2.0],
            [1.0, 3.0, 4.0],
        ]
    )

    # Pairwise distances: d(0, 1) = 1, d(0, 2) = 2, d(1, 2) = 2.
    np.testing.assert_allclose(
        mean_hamming_distances(pbest),
        [1.5, 1.5, 2.0],
    )


def test_migration_moves_the_worst_particle_when_distances_are_alike():
    # All coordinates differ, so every mean distance is the same.
    pbest = np.arange(12.0).reshape(4, 3)
    fitness = np.array([3.0, 1.0, 9.0, 5.0])

    assert select_migration(pbest, fitness) == (1, 2)


def test_migration_moves_the_closest_particle_when_distances_vary():
    # Mean distances: 5/3, 2, 7/3, 8/3, so particle 0 is the closest.
    pbest = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 2.0],
            [1.0, 3.0, 4.0],
            [5.0, 6.0, 1.0],
        ]
    )
    fitness = np.array([3.0, 4.0, 9.0, 1.0])

    assert select_migration(pbest, fitness) == (3, 0)
