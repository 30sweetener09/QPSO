
import numpy as np
import pytest

from algorithms.base import Algorithm
from evaluation.execution.runner import run_once


class SphereBenchmark:
    function_id = 1
    dimension = 2
    lower_bound = np.array([-5.0, -5.0])
    upper_bound = np.array([5.0, 5.0])
    optimum = 0.0

    def evaluate(self, population):
        population = np.asarray(population, dtype=np.float64)
        return np.sum(population ** 2, axis=1)


class RandomSearch(Algorithm):
    algorithm_name = "RandomSearch"

    def __init__(self, batch_size=3):
        super().__init__(batch_size=batch_size)
        self.batch_size = batch_size

    def optimize(self, evaluator, rng):
        while evaluator.remaining_fes > 0:
            batch_size = min(
                self.batch_size,
                evaluator.remaining_fes,
            )

            population = rng.uniform(
                evaluator.lower_bound,
                evaluator.upper_bound,
                size=(batch_size, evaluator.dimension),
            )

            evaluator.evaluate(population)


class NoEvaluation(Algorithm):
    algorithm_name = "NoEvaluation"

    def optimize(self, evaluator, rng):
        return None


def create_run(
    *,
    algorithm=None,
    benchmark=None,
    benchmark_name=None,
    function_id=1,
    dimension=2,
    max_fes=10,
    run_id=1,
    random_seed=123,
):
    if algorithm is None:
        algorithm = RandomSearch()

    if benchmark is None:
        benchmark = SphereBenchmark()

    return run_once(
        algorithm=algorithm,
        benchmark=benchmark,
        benchmark_name=benchmark_name,
        function_id=function_id,
        dimension=dimension,
        max_fes=max_fes,
        run_id=run_id,
        random_seed=random_seed,
    )


def test_run_once_returns_complete_result():
    result = create_run(
        benchmark_name="TestSuite",
    )

    assert result.algorithm_name == "RandomSearch"
    assert result.benchmark_name == "TestSuite"

    assert result.function_id == 1
    assert result.dimension == 2

    assert result.run_id == 1
    assert result.random_seed == 123

    assert result.n_evaluations == 10
    assert result.best_solution.shape == (2,)

    assert np.isfinite(result.best_fitness)
    assert np.isfinite(result.best_error)
    assert result.best_error >= 0

    assert result.runtime_seconds >= 0

    assert result.metadata["max_fes"] == 10
    assert result.metadata["algorithm_config"] == {
        "batch_size": 3
    }

    assert result.history_fes[-1] == 10


def test_run_once_uses_benchmark_class_name_by_default():
    result = create_run()

    assert result.benchmark_name == "SphereBenchmark"


def test_run_once_is_reproducible_with_same_seed():
    first = create_run(random_seed=2026)
    second = create_run(random_seed=2026)

    np.testing.assert_array_equal(
        first.best_solution,
        second.best_solution,
    )

    assert first.best_fitness == second.best_fitness
    assert first.best_error == second.best_error

    np.testing.assert_array_equal(
        first.history_fes,
        second.history_fes,
    )

    np.testing.assert_array_equal(
        first.history_best_error,
        second.history_best_error,
    )


def test_run_once_rejects_algorithm_without_evaluations():
    with pytest.raises(
        RuntimeError,
        match="without evaluating",
    ):
        create_run(
            algorithm=NoEvaluation(),
        )


def test_run_once_rejects_dimension_mismatch():
    with pytest.raises(
        ValueError,
        match="dimension",
    ):
        create_run(dimension=3)


def test_run_once_rejects_function_id_mismatch():
    with pytest.raises(
        ValueError,
        match="function_id",
    ):
        create_run(function_id=2)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"max_fes": 0}, ValueError),
        ({"run_id": 0}, ValueError),
        ({"random_seed": -1}, ValueError),
        ({"random_seed": 1.5}, TypeError),
        ({"dimension": 0}, ValueError),
        ({"function_id": 0}, ValueError),
    ],
)
def test_run_once_validates_arguments(kwargs, error):
    with pytest.raises(error):
        create_run(**kwargs)


def test_run_once_rejects_boolean_integer_arguments():
    with pytest.raises(TypeError):
        create_run(random_seed=True)


def test_run_once_rejects_non_algorithm():
    with pytest.raises(
        TypeError,
        match="Algorithm",
    ):
        create_run(algorithm=object())


def test_run_once_rejects_empty_benchmark_name():
    with pytest.raises(
        ValueError,
        match="benchmark_name",
    ):
        create_run(benchmark_name="   ")
