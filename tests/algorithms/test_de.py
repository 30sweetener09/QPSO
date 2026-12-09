
import numpy as np
import pytest

from algorithms.de import DE
from evaluation.tracking.budget import BudgetEvaluator


class SphereBenchmark:
    dimension = 5
    lower_bound = -5.0
    upper_bound = 5.0
    optimum = 0.0

    def evaluate(self, population):
        population = np.asarray(population)
        return np.sum(population**2, axis=1)


@pytest.mark.parametrize(
    "max_fes",
    [4, 5, 10, 30, 31, 50, 100],
)
def test_de_respects_fes_budget(max_fes):
    evaluator = BudgetEvaluator(
        benchmark=SphereBenchmark(),
        max_fes=max_fes,
    )

    algorithm = DE(population_size=30)

    algorithm.optimize(
        evaluator=evaluator,
        rng=np.random.default_rng(42),
    )

    assert evaluator.n_evaluations == max_fes


def test_de_best_fitness_is_finite():
    evaluator = BudgetEvaluator(
        benchmark=SphereBenchmark(),
        max_fes=100,
    )

    algorithm = DE(population_size=30)

    algorithm.optimize(
        evaluator=evaluator,
        rng=np.random.default_rng(42),
    )

    assert np.isfinite(evaluator.best_fitness)
    assert evaluator.best_error >= 0


def test_de_reproducibility():
    def run_with_seed(seed):
        evaluator = BudgetEvaluator(
            benchmark=SphereBenchmark(),
            max_fes=100,
        )

        algorithm = DE(population_size=30)

        algorithm.optimize(
            evaluator=evaluator,
            rng=np.random.default_rng(seed),
        )

        return evaluator.best_fitness

    result_a = run_with_seed(123)
    result_b = run_with_seed(123)

    assert result_a == result_b


def test_de_does_not_exceed_bounds():
    evaluator = BudgetEvaluator(
        benchmark=SphereBenchmark(),
        max_fes=100,
    )

    algorithm = DE(
        population_size=10,
        mutation_factor=2.0,
    )

    algorithm.optimize(
        evaluator=evaluator,
        rng=np.random.default_rng(42),
    )

    assert np.all(evaluator.best_solution >= -5.0)
    assert np.all(evaluator.best_solution <= 5.0)


def test_de_rejects_budget_smaller_than_four():
    evaluator = BudgetEvaluator(
        benchmark=SphereBenchmark(),
        max_fes=3,
    )

    algorithm = DE()

    with pytest.raises(ValueError, match="max_fes >= 4"):
        algorithm.optimize(
            evaluator=evaluator,
            rng=np.random.default_rng(42),
        )


@pytest.mark.parametrize(
    "config",
    [
        {"population_size": 3},
        {"population_size": 0},
        {"mutation_factor": 0.0},
        {"mutation_factor": 2.1},
        {"crossover_rate": -0.1},
        {"crossover_rate": 1.1},
    ],
)
def test_de_rejects_invalid_parameters(config):
    with pytest.raises(ValueError):
        DE(**config)


def test_de_uses_default_parameters():
    algorithm = DE()

    assert algorithm.population_size == 30
    assert algorithm.mutation_factor == 0.5
    assert algorithm.crossover_rate == 0.9
