
import numpy as np
import pytest

from evaluation.results.benchmark_metadata import (
    build_benchmark_config,
)


class DummyBenchmark:
    function_id = 1
    dimension = 10
    optimum = 100.0

    @property
    def bounds(self):
        return (
            np.full(10, -100.0),
            np.full(10, 100.0),
        )


def test_build_benchmark_config():
    benchmark = DummyBenchmark()

    config = build_benchmark_config(
        benchmark,
        benchmark_name="CEC2017",
        function_id=1,
        dimension=10,
        max_fes=100_000,
    )

    assert config["benchmark_name"] == "CEC2017"
    assert config["function_id"] == 1
    assert config["dimension"] == 10
    assert config["max_fes"] == 100_000
    assert config["optimum"] == 100.0
    assert config["error_threshold"] == 1e-8

    assert config["lower_bound"] == [-100.0] * 10
    assert config["upper_bound"] == [100.0] * 10


def test_reject_dimension_mismatch():
    benchmark = DummyBenchmark()

    with pytest.raises(ValueError):
        build_benchmark_config(
            benchmark,
            benchmark_name="CEC2017",
            function_id=1,
            dimension=20,
            max_fes=100_000,
        )


def test_reject_function_id_mismatch():
    benchmark = DummyBenchmark()

    with pytest.raises(ValueError):
        build_benchmark_config(
            benchmark,
            benchmark_name="CEC2017",
            function_id=2,
            dimension=10,
            max_fes=100_000,
        )


def test_reject_invalid_max_fes():
    benchmark = DummyBenchmark()

    with pytest.raises(ValueError):
        build_benchmark_config(
            benchmark,
            benchmark_name="CEC2017",
            function_id=1,
            dimension=10,
            max_fes=0,
        )


def test_reject_invalid_error_threshold():
    benchmark = DummyBenchmark()

    with pytest.raises(ValueError):
        build_benchmark_config(
            benchmark,
            benchmark_name="CEC2017",
            function_id=1,
            dimension=10,
            max_fes=100_000,
            error_threshold=0,
        )
