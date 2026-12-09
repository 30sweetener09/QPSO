
import numpy as np
import pytest

from benchmarks.cec2022.loader import (
    CEC2022Benchmark,
    SUPPORTED_FUNCTIONS,
    SUPPORTED_DIMENSIONS,
)


@pytest.mark.parametrize(
    "function_id",
    sorted(SUPPORTED_FUNCTIONS),
)
@pytest.mark.parametrize(
    "dimension",
    sorted(SUPPORTED_DIMENSIONS),
)
def test_cec2022_evaluate_batch(function_id, dimension):
    benchmark = CEC2022Benchmark(
        function_id=function_id,
        dimension=dimension,
    )

    rng = np.random.default_rng(
        seed=function_id * 100 + dimension
    )

    population = rng.uniform(
        -100.0,
        100.0,
        size=(5, dimension),
    )

    fitness = benchmark.evaluate(population)

    assert fitness.shape == (5,)
    assert np.isfinite(fitness).all()


def test_cec2022_single_solution():
    benchmark = CEC2022Benchmark(
        function_id=1,
        dimension=10,
    )

    rng = np.random.default_rng(42)
    solution = rng.uniform(-100, 100, size=10)

    single_fitness = benchmark.evaluate(solution)

    batch_fitness = benchmark.evaluate(
        solution.reshape(1, -1)
    )

    assert single_fitness.shape == (1,)

    np.testing.assert_allclose(
        single_fitness,
        batch_fitness,
    )


def test_cec2022_reject_unsupported_function():
    with pytest.raises(ValueError):
        CEC2022Benchmark(
            function_id=13,
            dimension=10,
        )


def test_cec2022_reject_unsupported_dimension():
    with pytest.raises(ValueError):
        CEC2022Benchmark(
            function_id=1,
            dimension=30,
        )


def test_cec2022_reject_wrong_population_dimension():
    benchmark = CEC2022Benchmark(
        function_id=1,
        dimension=10,
    )

    population = np.zeros((5, 20))

    with pytest.raises(ValueError):
        benchmark.evaluate(population)
