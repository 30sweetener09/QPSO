import numpy as np
import pytest

from algorithms.lshade import (
    LSHADE,
    TERMINAL,
    reduced_population_size,
    updated_cr_memory,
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


def run_lshade(seed, max_fes=1000, algorithm=None):
    benchmark = RecordingSphere()

    evaluator = BudgetEvaluator(
        benchmark=benchmark,
        max_fes=max_fes,
    )

    if algorithm is None:
        algorithm = LSHADE()

    algorithm.optimize(
        evaluator,
        np.random.default_rng(seed),
    )

    return evaluator, benchmark


def test_lshade_default_config():
    algorithm = LSHADE()

    assert algorithm.algorithm_name == "LSHADE"
    assert algorithm.config == {
        "initial_population_rate": 18,
        "min_population_size": 4,
        "memory_size": 6,
        "p_best": 0.11,
        "archive_rate": 2.6,
    }


@pytest.mark.parametrize(
    "config",
    [
        {"initial_population_rate": 0},
        {"min_population_size": 3},
        {"memory_size": 0},
        {"p_best": 0},
        {"archive_rate": -1},
    ],
)
def test_lshade_rejects_invalid_config(config):
    with pytest.raises(ValueError):
        LSHADE(**config)


@pytest.mark.parametrize(
    "max_fes",
    [1, 89, 90, 91, 250, 1000],
)
def test_lshade_uses_exact_fes_budget(max_fes):
    evaluator, _ = run_lshade(seed=42, max_fes=max_fes)

    assert evaluator.n_evaluations == max_fes


def test_lshade_respects_bounds():
    _, benchmark = run_lshade(seed=42, max_fes=3000)
    evaluated = np.vstack(benchmark.batches)

    assert evaluated.min() >= -5.0
    assert evaluated.max() <= 5.0


def test_lshade_is_reproducible():
    first, _ = run_lshade(seed=42)
    second, _ = run_lshade(seed=42)
    other, _ = run_lshade(seed=43)

    np.testing.assert_array_equal(
        first.best_solution,
        second.best_solution,
    )

    assert first.best_fitness != other.best_fitness


def test_lshade_instance_keeps_no_run_state():
    algorithm = LSHADE()

    first, _ = run_lshade(seed=7, algorithm=algorithm)
    second, _ = run_lshade(seed=7, algorithm=algorithm)

    assert first.best_fitness == second.best_fitness


def test_lshade_optimizes_sphere():
    evaluator, _ = run_lshade(seed=42, max_fes=10000)

    assert evaluator.best_fitness < 1e-4


def test_lshade_is_registered():
    assert AlgorithmRegistry.get("LSHADE") is LSHADE
    assert isinstance(AlgorithmRegistry.create("LSHADE".lower()), LSHADE)


def test_population_size_decreases_linearly():
    assert reduced_population_size(180, 4, 0, 1000) == 180
    assert reduced_population_size(180, 4, 500, 1000) == 92
    assert reduced_population_size(180, 4, 1000, 1000) == 4


def test_lshade_batches_shrink_from_18d_to_4():
    _, benchmark = run_lshade(seed=42, max_fes=5000)
    sizes = [len(batch) for batch in benchmark.batches]

    assert sizes[0] == 18 * 5
    assert sizes == sorted(sizes, reverse=True)
    # The last batch may be cut by the budget.
    assert sizes[-2] <= 5


def test_cr_memory_uses_the_lehmer_mean():
    value = updated_cr_memory(
        0.5,
        np.array([0.2, 0.8]),
        np.array([0.25, 0.75]),
    )

    assert value == pytest.approx(0.49 / 0.65)


def test_cr_memory_terminal_value_is_permanent():
    weights = np.array([0.5, 0.5])

    assert updated_cr_memory(0.5, np.zeros(2), weights) == TERMINAL
    assert updated_cr_memory(TERMINAL, np.ones(2), weights) == TERMINAL