
from types import SimpleNamespace

import numpy as np
import pytest

from algorithms.base import Algorithm
from evaluation.execution import experiment as experiment_module
from evaluation.execution.experiment import run_experiment
from evaluation.results.result import RunResult


class DummyAlgorithm(Algorithm):
    """Minimal algorithm used only for testing experiment execution."""

    algorithm_name = "Dummy"

    def __init__(self):
        super().__init__(population_size=4)

    def optimize(self, evaluator, rng):
        pass


@pytest.fixture
def algorithm_factory():
    return DummyAlgorithm


@pytest.fixture
def benchmark():
    return SimpleNamespace(
        dimension=2,
        function_id=1,
        optimum=100.0,
        bounds=(
            np.full(2, -100.0),
            np.full(2, 100.0),
        ),
    )


def make_run_result(
    *,
    run_id,
    random_seed,
    max_fes,
):
    """Create deterministic output for one mocked run."""

    best_error = float(run_id)

    return RunResult(
        algorithm_name="Dummy",
        benchmark_name="TEST",
        function_id=1,
        dimension=2,
        run_id=run_id,
        random_seed=random_seed,
        best_solution=np.array(
            [0.1, 0.2],
            dtype=np.float64,
        ),
        best_fitness=best_error,
        best_error=best_error,
        n_evaluations=max_fes,
        runtime_seconds=0.1,
        history_fes=np.array(
            [1, 2, max_fes],
            dtype=np.int64,
        ),
        history_best_error=np.array(
            [best_error + 2, best_error + 1, best_error],
            dtype=np.float64,
        ),
        metadata={},
    )


@pytest.fixture
def experiment_args(
    algorithm_factory,
    benchmark,
    tmp_path,
):
    return {
        "algorithm_factory": algorithm_factory,
        "benchmark": benchmark,
        "benchmark_name": "TEST",
        "function_id": 1,
        "dimension": 2,
        "max_fes": 10,
        "num_runs": 5,
        "base_seed": 42,
        "checkpoint_dir": tmp_path / "checkpoints",
        "resume": True,
    }


def test_resume_continues_only_missing_runs(
    monkeypatch,
    experiment_args,
):
    """
    Simulate interruption after two completed runs.

    The second execution should only execute runs 3, 4 and 5.
    """

    executed_run_ids = []

    def fake_run_once(
        algorithm,
        benchmark,
        **kwargs,
    ):
        run_id = kwargs["run_id"]
        random_seed = kwargs["random_seed"]
        max_fes = kwargs["max_fes"]

        executed_run_ids.append(run_id)

        # Simulate interruption before run 3 completes.
        if run_id == 3 and executed_run_ids.count(3) == 1:
            raise RuntimeError("Simulated interruption")

        return make_run_result(
            run_id=run_id,
            random_seed=random_seed,
            max_fes=max_fes,
        )

    monkeypatch.setattr(
        experiment_module,
        "run_once",
        fake_run_once,
    )

    # First execution: runs 1 and 2 are saved.
    with pytest.raises(
        RuntimeError,
        match="Simulated interruption",
    ):
        run_experiment(**experiment_args)

    # Second execution: restore runs 1 and 2,
    # then execute runs 3, 4 and 5.
    result = run_experiment(**experiment_args)

    assert executed_run_ids == [1, 2, 3, 3, 4, 5]

    assert len(result.runs) == 5

    assert [
        run.run_id for run in result.runs
    ] == [1, 2, 3, 4, 5]


def test_resume_does_not_rerun_completed_experiment(
    monkeypatch,
    experiment_args,
):
    """A fully checkpointed experiment should not execute again."""

    executed_run_ids = []

    def fake_run_once(
        algorithm,
        benchmark,
        **kwargs,
    ):
        run_id = kwargs["run_id"]
        executed_run_ids.append(run_id)

        return make_run_result(
            run_id=run_id,
            random_seed=kwargs["random_seed"],
            max_fes=kwargs["max_fes"],
        )

    monkeypatch.setattr(
        experiment_module,
        "run_once",
        fake_run_once,
    )

    first_result = run_experiment(**experiment_args)

    assert executed_run_ids == [1, 2, 3, 4, 5]

    # Run the same experiment again.
    second_result = run_experiment(**experiment_args)

    # No additional run should be executed.
    assert executed_run_ids == [1, 2, 3, 4, 5]

    assert len(second_result.runs) == 5

    np.testing.assert_array_equal(
        [run.best_error for run in first_result.runs],
        [run.best_error for run in second_result.runs],
    )


def test_resume_false_reexecutes_all_runs(
    monkeypatch,
    experiment_args,
):
    """resume=False should ignore existing checkpoints."""

    executed_run_ids = []

    def fake_run_once(
        algorithm,
        benchmark,
        **kwargs,
    ):
        run_id = kwargs["run_id"]
        executed_run_ids.append(run_id)

        return make_run_result(
            run_id=run_id,
            random_seed=kwargs["random_seed"],
            max_fes=kwargs["max_fes"],
        )

    monkeypatch.setattr(
        experiment_module,
        "run_once",
        fake_run_once,
    )

    # First execution.
    run_experiment(**experiment_args)

    assert executed_run_ids == [1, 2, 3, 4, 5]

    # Execute all runs again, ignoring checkpoints.
    rerun_args = {
        **experiment_args,
        "resume": False,
    }

    result = run_experiment(**rerun_args)

    assert executed_run_ids == [
        1, 2, 3, 4, 5,
        1, 2, 3, 4, 5,
    ]

    assert len(result.runs) == 5


def test_resume_preserves_random_seeds(
    monkeypatch,
    experiment_args,
):
    """Restored and newly executed runs must use the same seeds."""

    recorded_seeds = {}

    def fake_run_once(
        algorithm,
        benchmark,
        **kwargs,
    ):
        run_id = kwargs["run_id"]
        random_seed = kwargs["random_seed"]

        recorded_seeds[run_id] = random_seed

        return make_run_result(
            run_id=run_id,
            random_seed=random_seed,
            max_fes=kwargs["max_fes"],
        )

    monkeypatch.setattr(
        experiment_module,
        "run_once",
        fake_run_once,
    )

    first_result = run_experiment(**experiment_args)

    first_seeds = {
        run.run_id: run.random_seed
        for run in first_result.runs
    }

    second_result = run_experiment(**experiment_args)

    second_seeds = {
        run.run_id: run.random_seed
        for run in second_result.runs
    }

    assert first_seeds == second_seeds
    assert recorded_seeds == first_seeds


def test_resume_recalculates_statistics_from_all_runs(
    monkeypatch,
    experiment_args,
):
    """Statistics must include both restored and new runs."""

    def fake_run_once(
        algorithm,
        benchmark,
        **kwargs,
    ):
        return make_run_result(
            run_id=kwargs["run_id"],
            random_seed=kwargs["random_seed"],
            max_fes=kwargs["max_fes"],
        )

    monkeypatch.setattr(
        experiment_module,
        "run_once",
        fake_run_once,
    )

    result = run_experiment(**experiment_args)

    expected_errors = np.array(
        [1.0, 2.0, 3.0, 4.0, 5.0]
    )

    assert result.statistics.number_of_runs == 5
    assert result.statistics.best == 1.0
    assert result.statistics.worst == 5.0
    assert result.statistics.mean == 3.0
    assert result.statistics.median == 3.0

    np.testing.assert_array_equal(
        [run.best_error for run in result.runs],
        expected_errors,
    )

    assert len(result.convergence.fes) > 0
