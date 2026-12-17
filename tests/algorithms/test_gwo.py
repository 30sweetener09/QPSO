import numpy as np
import pytest

from algorithms.gwo import GWO
from algorithms.registry import AlgorithmRegistry
from evaluation.tracking.budget import BudgetEvaluator


class RecordingSphere:
    """Sphere function that records every evaluated batch."""

    dimension = 5
    lower_bound = -5.0
    upper_bound = 5.0
    optimum = 0.0

    def __init__(self):
        self.batch_sizes = []
        self.min_seen = np.inf
        self.max_seen = -np.inf

    def evaluate(self, population):
        population = np.asarray(population)

        self.batch_sizes.append(len(population))
        self.min_seen = min(self.min_seen, float(population.min()))
        self.max_seen = max(self.max_seen, float(population.max()))

        return np.sum(population**2, axis=1)


def run_gwo(seed, max_fes=1000, algorithm=None):
    benchmark = RecordingSphere()

    evaluator = BudgetEvaluator(
        benchmark=benchmark,
        max_fes=max_fes,
    )

    if algorithm is None:
        algorithm = GWO()

    algorithm.optimize(
        evaluator,
        np.random.default_rng(seed),
    )

    return evaluator, benchmark


def test_gwo_default_config():
    algorithm = GWO()

    assert algorithm.algorithm_name == "GWO"
    assert algorithm.population_size == 30


@pytest.mark.parametrize(
    "population_size",
    [0, 1, 2],
)
def test_gwo_rejects_population_smaller_than_three(population_size):
    with pytest.raises(ValueError):
        GWO(population_size=population_size)


@pytest.mark.parametrize(
    "max_fes",
    [1, 29, 30, 31, 100, 1000],
)
def test_gwo_uses_exact_fes_budget(max_fes):
    evaluator, _ = run_gwo(seed=42, max_fes=max_fes)

    assert evaluator.n_evaluations == max_fes


def test_gwo_first_batch_is_the_whole_pack():
    _, benchmark = run_gwo(seed=42)

    assert benchmark.batch_sizes[0] == 30


def test_gwo_respects_bounds():
    _, benchmark = run_gwo(seed=42, max_fes=3000)

    assert benchmark.min_seen >= -5.0
    assert benchmark.max_seen <= 5.0


def test_gwo_is_reproducible():
    first, _ = run_gwo(seed=42)
    second, _ = run_gwo(seed=42)

    np.testing.assert_array_equal(
        first.best_solution,
        second.best_solution,
    )

    assert first.best_fitness == second.best_fitness


def test_gwo_instance_keeps_no_run_state():
    algorithm = GWO()

    first, _ = run_gwo(seed=7, algorithm=algorithm)
    second, _ = run_gwo(seed=7, algorithm=algorithm)

    assert first.best_fitness == second.best_fitness


def test_gwo_optimizes_sphere():
    evaluator, _ = run_gwo(seed=42, max_fes=5000)

    assert evaluator.best_fitness < 1e-4


def test_gwo_is_registered():
    assert AlgorithmRegistry.get("GWO") is GWO
    assert isinstance(AlgorithmRegistry.create("gwo"), GWO)
