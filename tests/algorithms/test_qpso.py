import numpy as np
import pytest

from algorithms.qpso import QPSO
from evaluation.tracking.budget import BudgetEvaluator


class SphereBenchmark:
    dimension = 5
    lower_bound = -5.0
    upper_bound = 5.0
    optimum = 0.0

    def evaluate(self, population):
        population = np.asarray(population)

        return np.sum(population**2, axis=1)


def run_qpso(seed):
    benchmark = SphereBenchmark()

    evaluator = BudgetEvaluator(
        benchmark=benchmark,
        max_fes=1000,
    )

    algorithm = QPSO(population_size=30)

    algorithm.optimize(
        evaluator,
        np.random.default_rng(seed),
    )

    return evaluator


def test_qpso_default_config():
    algorithm = QPSO()

    assert algorithm.algorithm_name == "QPSO"
    assert algorithm.population_size == 30
    assert algorithm.beta_max == 1.0
    assert algorithm.beta_min == 0.5


@pytest.mark.parametrize(
    "config",
    [
        {"population_size": 1},
        {"beta_max": 0},
        {"beta_min": 0},
        {"beta_max": 0.5, "beta_min": 1.0},
    ],
)
def test_qpso_rejects_invalid_config(config):
    with pytest.raises(ValueError):
        QPSO(**config)


def test_qpso_respects_fes_budget():
    evaluator = run_qpso(seed=42)

    assert evaluator.n_evaluations == 1000


def test_qpso_respects_bounds():
    evaluator = run_qpso(seed=42)

    assert np.all(evaluator.best_solution >= -5.0)
    assert np.all(evaluator.best_solution <= 5.0)


def test_qpso_is_reproducible():
    first = run_qpso(seed=42)
    second = run_qpso(seed=42)

    np.testing.assert_array_equal(
        first.best_solution,
        second.best_solution,
    )

    assert first.best_fitness == second.best_fitness


def test_qpso_optimizes_sphere():
    evaluator = run_qpso(seed=42)

    assert evaluator.best_fitness < 25.0
