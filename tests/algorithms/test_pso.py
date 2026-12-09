import numpy as np
import pytest

from algorithms.pso import PSO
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
    [1, 10, 30, 31, 50, 100],
)
def test_pso_respects_fes_budget(max_fes):
    benchmark = SphereBenchmark()

    evaluator = BudgetEvaluator(
        benchmark=benchmark,
        max_fes=max_fes,
    )

    algorithm = PSO(population_size=30)

    rng = np.random.default_rng(42)

    algorithm.optimize(
        evaluator=evaluator,
        rng=rng,
    )

    assert evaluator.n_evaluations == max_fes


def test_pso_best_fitness_is_finite():
    benchmark = SphereBenchmark()

    evaluator = BudgetEvaluator(
        benchmark=benchmark,
        max_fes=100,
    )

    algorithm = PSO(population_size=30)

    algorithm.optimize(
        evaluator=evaluator,
        rng=np.random.default_rng(42),
    )

    assert np.isfinite(evaluator.best_fitness)
    assert evaluator.best_error >= 0


def test_pso_reproducibility():
    def run_with_seed(seed):
        evaluator = BudgetEvaluator(
            benchmark=SphereBenchmark(),
            max_fes=100,
        )

        algorithm = PSO(population_size=30)

        algorithm.optimize(
            evaluator=evaluator,
            rng=np.random.default_rng(seed),
        )

        return evaluator.best_fitness

    result_a = run_with_seed(123)
    result_b = run_with_seed(123)

    assert result_a == result_b