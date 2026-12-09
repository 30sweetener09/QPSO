
import numpy as np
import pytest

from evaluation.tracking.budget import BudgetEvaluator


class SphereBenchmark:
    """Simple benchmark for testing BudgetEvaluator."""

    function_id = 1
    dimension = 2
    lower_bound = np.array([-5.0, -5.0])
    upper_bound = np.array([5.0, 5.0])
    optimum = 0.0

    def evaluate(self, population):
        population = np.asarray(population, dtype=np.float64)
        return np.sum(population ** 2, axis=1)


def test_evaluate_single_solution():
    evaluator = BudgetEvaluator(
        benchmark=SphereBenchmark(),
        max_fes=5,
    )

    fitness = evaluator.evaluate(
        np.array([1.0, 2.0])
    )

    np.testing.assert_allclose(fitness, [5.0])

    assert evaluator.n_evaluations == 1
    assert evaluator.remaining_fes == 4
    assert evaluator.best_fitness == pytest.approx(5.0)
    assert evaluator.best_error == pytest.approx(5.0)

    np.testing.assert_array_equal(
        evaluator.best_solution,
        [1.0, 2.0],
    )


def test_evaluate_population():
    evaluator = BudgetEvaluator(
        benchmark=SphereBenchmark(),
        max_fes=5,
    )

    population = np.array([
        [2.0, 2.0],
        [0.5, 0.5],
        [1.0, 1.0],
    ])

    fitness = evaluator.evaluate(population)

    np.testing.assert_allclose(
        fitness,
        [8.0, 0.5, 2.0],
    )

    assert evaluator.n_evaluations == 3
    assert evaluator.best_fitness == pytest.approx(0.5)
    assert evaluator.best_error == pytest.approx(0.5)

    np.testing.assert_allclose(
        evaluator.best_solution,
        [0.5, 0.5],
    )


def test_evaluate_updates_best_so_far():
    evaluator = BudgetEvaluator(
        benchmark=SphereBenchmark(),
        max_fes=5,
    )

    evaluator.evaluate(
        np.array([[1.0, 1.0]])
    )

    evaluator.evaluate(
        np.array([[2.0, 2.0]])
    )

    assert evaluator.best_fitness == pytest.approx(2.0)
    assert evaluator.best_error == pytest.approx(2.0)

    np.testing.assert_array_equal(
        evaluator.history_fes,
        [1, 2],
    )

    np.testing.assert_allclose(
        evaluator.history_best_error,
        [2.0, 2.0],
    )


def test_best_solution_returns_copy():
    evaluator = BudgetEvaluator(
        benchmark=SphereBenchmark(),
        max_fes=5,
    )

    evaluator.evaluate(
        np.array([[1.0, 1.0]])
    )

    solution = evaluator.best_solution
    solution[:] = 99.0

    np.testing.assert_array_equal(
        evaluator.best_solution,
        [1.0, 1.0],
    )


def test_budget_cannot_be_exceeded():
    evaluator = BudgetEvaluator(
        benchmark=SphereBenchmark(),
        max_fes=2,
    )

    evaluator.evaluate(
        np.zeros((2, 2))
    )

    with pytest.raises(
        ValueError,
        match="Evaluation budget exceeded",
    ):
        evaluator.evaluate(
            np.zeros((1, 2))
        )

    assert evaluator.n_evaluations == 2
    assert evaluator.remaining_fes == 0


def test_empty_population_returns_empty_array():
    evaluator = BudgetEvaluator(
        benchmark=SphereBenchmark(),
        max_fes=5,
    )

    fitness = evaluator.evaluate(
        np.empty((0, 2))
    )

    assert fitness.shape == (0,)
    assert evaluator.n_evaluations == 0


@pytest.mark.parametrize(
    "population",
    [
        np.zeros((2, 3)),
        np.zeros((1, 2, 1)),
        np.array([[np.nan, 0.0]]),
        np.array([[np.inf, 0.0]]),
    ],
)
def test_invalid_population_is_rejected(population):
    evaluator = BudgetEvaluator(
        benchmark=SphereBenchmark(),
        max_fes=5,
    )

    with pytest.raises(ValueError):
        evaluator.evaluate(population)

    assert evaluator.n_evaluations == 0


def test_non_finite_benchmark_output_is_rejected():
    class BadBenchmark(SphereBenchmark):
        def evaluate(self, population):
            return np.full(
                population.shape[0],
                np.nan,
            )

    evaluator = BudgetEvaluator(
        benchmark=BadBenchmark(),
        max_fes=5,
    )

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        evaluator.evaluate(np.zeros((1, 2)))

    assert evaluator.n_evaluations == 0


def test_wrong_benchmark_output_shape_is_rejected():
    class BadBenchmark(SphereBenchmark):
        def evaluate(self, population):
            return np.zeros((population.shape[0], 1))

    evaluator = BudgetEvaluator(
        benchmark=BadBenchmark(),
        max_fes=5,
    )

    with pytest.raises(
        RuntimeError,
        match="one-dimensional array",
    ):
        evaluator.evaluate(np.zeros((2, 2)))

    assert evaluator.n_evaluations == 0


def test_fitness_below_declared_optimum_is_rejected():
    class InconsistentBenchmark(SphereBenchmark):
        def evaluate(self, population):
            return np.full(
                population.shape[0],
                -1.0,
            )

    evaluator = BudgetEvaluator(
        benchmark=InconsistentBenchmark(),
        max_fes=5,
    )

    with pytest.raises(
        RuntimeError,
        match="below its declared optimum",
    ):
        evaluator.evaluate(np.zeros((1, 2)))

    assert evaluator.n_evaluations == 0


def test_tiny_negative_rounding_error_is_clamped_to_zero():
    class RoundoffBenchmark(SphereBenchmark):
        def evaluate(self, population):
            return np.full(
                population.shape[0],
                -1e-12,
            )

    evaluator = BudgetEvaluator(
        benchmark=RoundoffBenchmark(),
        max_fes=5,
    )

    evaluator.evaluate(np.zeros((1, 2)))

    assert evaluator.best_error == 0.0


def test_reset_clears_all_state():
    evaluator = BudgetEvaluator(
        benchmark=SphereBenchmark(),
        max_fes=5,
    )

    evaluator.evaluate(
        np.array([[1.0, 1.0]])
    )

    evaluator.reset()

    assert evaluator.n_evaluations == 0
    assert evaluator.remaining_fes == 5
    assert evaluator.best_solution is None
    assert np.isinf(evaluator.best_fitness)
    assert np.isinf(evaluator.best_error)

    assert evaluator.history_fes.size == 0
    assert evaluator.history_best_error.size == 0


@pytest.mark.parametrize(
    "max_fes",
    [0, -1],
)
def test_non_positive_budget_is_rejected(max_fes):
    with pytest.raises(ValueError):
        BudgetEvaluator(
            benchmark=SphereBenchmark(),
            max_fes=max_fes,
        )


def test_non_integer_budget_is_rejected():
    with pytest.raises(TypeError):
        BudgetEvaluator(
            benchmark=SphereBenchmark(),
            max_fes=2.5,
        )


def test_boolean_budget_is_rejected():
    with pytest.raises(TypeError):
        BudgetEvaluator(
            benchmark=SphereBenchmark(),
            max_fes=True,
        )

def test_scalar_bounds_are_expanded_to_dimension():
    benchmark = SphereBenchmark()

    evaluator = BudgetEvaluator(
        benchmark=benchmark,
        max_fes=100,
    )

    assert evaluator.lower_bound.shape == (benchmark.dimension,)
    assert evaluator.upper_bound.shape == (benchmark.dimension,)

    np.testing.assert_array_equal(
        evaluator.lower_bound,
        np.full(benchmark.dimension, -5.0),
    )

    np.testing.assert_array_equal(
        evaluator.upper_bound,
        np.full(benchmark.dimension, 5.0),
    )