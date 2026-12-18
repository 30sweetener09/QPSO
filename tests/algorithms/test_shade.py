import numpy as np
import pytest

from algorithms.shade import (
    SHADE,
    current_to_pbest_trials,
    random_indices,
    sample_scaling_factors,
    trim_archive,
    weighted_lehmer_mean,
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


def run_shade(seed, max_fes=1000, algorithm=None):
    benchmark = RecordingSphere()

    evaluator = BudgetEvaluator(
        benchmark=benchmark,
        max_fes=max_fes,
    )

    if algorithm is None:
        algorithm = SHADE()

    algorithm.optimize(
        evaluator,
        np.random.default_rng(seed),
    )

    return evaluator, benchmark


def test_shade_default_config():
    algorithm = SHADE()

    assert algorithm.algorithm_name == "SHADE"
    assert algorithm.config == {
        "population_size": 100,
        "memory_size": 100,
        "p_max": 0.2,
        "archive_rate": 1.0,
    }


@pytest.mark.parametrize(
    "config",
    [
        {"population_size": 3},
        {"memory_size": 0},
        {"p_max": 0},
        {"p_max": 1.5},
        {"archive_rate": -1},
    ],
)
def test_shade_rejects_invalid_config(config):
    with pytest.raises(ValueError):
        SHADE(**config)


@pytest.mark.parametrize(
    "max_fes",
    [1, 99, 100, 101, 250, 1000],
)
def test_shade_uses_exact_fes_budget(max_fes):
    evaluator, _ = run_shade(seed=42, max_fes=max_fes)

    assert evaluator.n_evaluations == max_fes


def test_shade_respects_bounds():
    _, benchmark = run_shade(seed=42, max_fes=3000)
    evaluated = np.vstack(benchmark.batches)

    assert evaluated.min() >= -5.0
    assert evaluated.max() <= 5.0


def test_shade_is_reproducible():
    first, _ = run_shade(seed=42)
    second, _ = run_shade(seed=42)
    other, _ = run_shade(seed=43)

    np.testing.assert_array_equal(
        first.best_solution,
        second.best_solution,
    )

    assert first.best_fitness != other.best_fitness


def test_shade_instance_keeps_no_run_state():
    algorithm = SHADE()

    first, _ = run_shade(seed=7, algorithm=algorithm)
    second, _ = run_shade(seed=7, algorithm=algorithm)

    assert first.best_fitness == second.best_fitness


def test_shade_optimizes_sphere():
    evaluator, _ = run_shade(seed=42, max_fes=10000)

    assert evaluator.best_fitness < 1e-4


def test_shade_is_registered():
    assert AlgorithmRegistry.get("SHADE") is SHADE
    assert isinstance(AlgorithmRegistry.create("SHADE".lower()), SHADE)


def test_scaling_factors_lie_in_the_valid_range():
    f = sample_scaling_factors(np.zeros(10_000), np.random.default_rng(0))

    assert f.min() > 0.0
    assert f.max() == 1.0


def test_random_indices_respect_exclusions():
    own = np.arange(4)
    rng = np.random.default_rng(0)

    for _ in range(200):
        r1 = random_indices(4, 4, [own], rng)
        r2 = random_indices(4, 4, [own, r1], rng)

        assert not np.any(r1 == own)
        assert not np.any((r2 == own) | (r2 == r1))


def test_weighted_lehmer_mean():
    values = np.array([0.2, 0.8])
    weights = np.array([0.25, 0.75])

    # (0.25 * 0.04 + 0.75 * 0.64) / (0.25 * 0.2 + 0.75 * 0.8)
    assert weighted_lehmer_mean(values, weights) == pytest.approx(0.49 / 0.65)


def test_trim_archive_keeps_distinct_members():
    archive = np.arange(10.0).reshape(10, 1)
    rng = np.random.default_rng(0)

    trimmed = trim_archive(archive, 4, rng)

    assert len(np.unique(trimmed)) == 4
    assert trim_archive(archive, 10, rng) is archive


def test_trials_outside_the_bounds_move_halfway_to_the_bound():
    # All individuals are at 4 except the best one at 5. With F = 1 and
    # an archive far below, mutants overshoot the upper bound 5.
    population = np.full((5, 2), 4.0)
    population[0] = 5.0
    fitness = np.array([0.0, 1.0, 1.0, 1.0, 1.0])
    archive = np.full((1000, 2), -5.0)

    trials = current_to_pbest_trials(
        population,
        fitness,
        archive,
        np.ones(5),
        np.ones(5),
        2,
        np.full(2, -5.0),
        np.full(2, 5.0),
        np.random.default_rng(0),
    )

    np.testing.assert_allclose(trials[1:], 4.5)
    np.testing.assert_allclose(trials[0], 5.0)