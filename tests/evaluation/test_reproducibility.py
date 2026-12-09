from dataclasses import fields

import numpy as np
import pytest

from algorithms.base import Algorithm
from evaluation.execution import experiment as experiment_module
from evaluation.execution.experiment import run_experiment


class SphereBenchmark:
    """Small deterministic benchmark for reproducibility tests."""

    benchmark_name = "Sphere"
    function_id = 1
    dimension = 5
    optimum = 0.0

    def __init__(self):
        self.lower_bound = np.full(self.dimension, -5.0)
        self.upper_bound = np.full(self.dimension, 5.0)

    @property
    def bounds(self):
        return self.lower_bound.copy(), self.upper_bound.copy()

    def evaluate(self, population):
        population = np.asarray(population, dtype=np.float64)
        return np.sum(population**2, axis=1)


class RandomSearch(Algorithm):
    """Random search whose behavior is controlled by the supplied RNG."""

    algorithm_name = "RandomSearch"

    def __init__(self, population_size=4):
        super().__init__(population_size=population_size)

    def optimize(self, evaluator, rng):
        while evaluator.remaining_fes >= self.config["population_size"]:
            population = rng.uniform(
                evaluator.lower_bound,
                evaluator.upper_bound,
                size=(
                    self.config["population_size"],
                    evaluator.dimension,
                ),
            )

            evaluator.evaluate(population)


@pytest.fixture
def algorithm_factory():
    return RandomSearch


@pytest.fixture
def benchmark():
    return SphereBenchmark()


@pytest.fixture
def experiment_args(algorithm_factory, benchmark):
    return {
        "algorithm_factory": algorithm_factory,
        "benchmark": benchmark,
        "benchmark_name": "Sphere",
        "function_id": 1,
        "dimension": 5,
        "max_fes": 40,
        "num_runs": 5,
        "base_seed": 42,
    }


def assert_run_results_equal(first, second):
    """Compare deterministic run outputs, excluding runtime."""

    assert first.algorithm_name == second.algorithm_name
    assert first.benchmark_name == second.benchmark_name
    assert first.function_id == second.function_id
    assert first.dimension == second.dimension
    assert first.run_id == second.run_id
    assert first.random_seed == second.random_seed

    np.testing.assert_array_equal(
        first.best_solution,
        second.best_solution,
    )

    assert first.best_fitness == second.best_fitness
    assert first.best_error == second.best_error
    assert first.n_evaluations == second.n_evaluations

    np.testing.assert_array_equal(
        first.history_fes,
        second.history_fes,
    )

    np.testing.assert_array_equal(
        first.history_best_error,
        second.history_best_error,
    )

    assert first.metadata == second.metadata


def assert_dataclass_equal(first, second):
    """Compare dataclass fields, including NumPy arrays."""

    assert type(first) is type(second)

    for item in fields(first):
        first_value = getattr(first, item.name)
        second_value = getattr(second, item.name)

        if isinstance(first_value, np.ndarray):
            np.testing.assert_array_equal(
                first_value,
                second_value,
                err_msg=f"Mismatch in {item.name}",
            )
        else:
            assert first_value == second_value, (
                f"Mismatch in {item.name}"
            )


def assert_experiments_equal(first, second):
    """Compare experiment outputs, excluding runtime and creation time."""

    assert first.algorithm_name == second.algorithm_name
    assert first.benchmark_name == second.benchmark_name
    assert first.function_id == second.function_id
    assert first.dimension == second.dimension
    assert first.max_fes == second.max_fes

    assert len(first.runs) == len(second.runs)

    for first_run, second_run in zip(first.runs, second.runs):
        assert_run_results_equal(first_run, second_run)

    assert_dataclass_equal(first.statistics, second.statistics)
    assert_dataclass_equal(first.convergence, second.convergence)

    assert (
        first.metadata.config_fingerprint
        == second.metadata.config_fingerprint
    )


def test_same_seed_produces_same_experiment_results(experiment_args):
    """Repeated experiments with the same seed must be reproducible."""

    first = run_experiment(**experiment_args)
    second = run_experiment(**experiment_args)

    assert_experiments_equal(first, second)


def test_same_seed_produces_same_run_seeds(experiment_args):
    """The child seeds must be stable for the same base seed."""

    first = run_experiment(**experiment_args)
    second = run_experiment(**experiment_args)

    first_seeds = [
        run.random_seed for run in first.runs
    ]

    second_seeds = [
        run.random_seed for run in second.runs
    ]

    assert first_seeds == second_seeds
    assert len(set(first_seeds)) == len(first_seeds)


def test_different_base_seed_produces_different_run_seeds(
    experiment_args,
):
    """Changing the base seed must change the generated run seeds."""

    first = run_experiment(**experiment_args)

    different_seed_args = {
        **experiment_args,
        "base_seed": 123,
    }

    second = run_experiment(**different_seed_args)

    first_seeds = [
        run.random_seed for run in first.runs
    ]

    second_seeds = [
        run.random_seed for run in second.runs
    ]

    assert first_seeds != second_seeds


def test_experiment_metadata_is_reproducible(experiment_args):
    """The same experiment configuration must have the same fingerprint."""

    first = run_experiment(**experiment_args)
    second = run_experiment(**experiment_args)

    assert first.metadata.base_seed == second.metadata.base_seed
    assert first.metadata.num_runs == second.metadata.num_runs

    assert (
        first.metadata.algorithm_config
        == second.metadata.algorithm_config
    )

    assert (
        first.metadata.benchmark_config
        == second.metadata.benchmark_config
    )

    assert (
        first.metadata.config_fingerprint
        == second.metadata.config_fingerprint
    )

    assert first.metadata.environment_config == second.metadata.environment_config


def test_resume_produces_same_results_as_full_execution(
    monkeypatch,
    experiment_args,
    tmp_path,
):
    """
    An interrupted experiment followed by resume must produce
    the same deterministic results as a complete execution.
    """

    # 1. Run the experiment without interruption.
    full_args = {
        **experiment_args,
        "checkpoint_dir": tmp_path / "full",
    }

    full_result = run_experiment(**full_args)

    # 2. Prepare a separate checkpoint directory.
    resume_args = {
        **experiment_args,
        "checkpoint_dir": tmp_path / "resumed",
    }

    original_run_once = experiment_module.run_once
    run_three_attempts = 0

    def interrupted_run_once(algorithm, benchmark, **kwargs):
        nonlocal run_three_attempts

        if kwargs["run_id"] == 3:
            run_three_attempts += 1

            if run_three_attempts == 1:
                raise RuntimeError("Simulated interruption")

        return original_run_once(
            algorithm,
            benchmark,
            **kwargs,
        )

    monkeypatch.setattr(
        experiment_module,
        "run_once",
        interrupted_run_once,
    )

    # 3. First attempt: runs 1 and 2 are saved,
    # then execution is interrupted at run 3.
    with pytest.raises(
        RuntimeError,
        match="Simulated interruption",
    ):
        run_experiment(**resume_args)

    # 4. Second attempt: restore completed runs and execute
    # the remaining runs.
    resumed_result = run_experiment(**resume_args)

    # 5. Compare full execution with resumed execution.
    assert_experiments_equal(
        full_result,
        resumed_result,
    )

    assert run_three_attempts == 2