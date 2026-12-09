
import json

import numpy as np
import pytest

from evaluation.results.result import RunResult
from evaluation.tracking.checkpoint import (
    checkpoint_path,
    load_run_checkpoint,
    save_run_checkpoint,
)


@pytest.fixture
def sample_run():
    """Create a sample completed optimization run."""

    return RunResult(
        algorithm_name="PSO",
        benchmark_name="CEC2017",
        function_id=1,
        dimension=10,
        run_id=1,
        random_seed=12345,
        best_solution=np.zeros(10, dtype=np.float64),
        best_fitness=101.5,
        best_error=1.5,
        n_evaluations=100,
        runtime_seconds=0.25,
        history_fes=np.array(
            [10, 50, 100],
            dtype=np.int64,
        ),
        history_best_error=np.array(
            [10.0, 5.0, 1.5],
            dtype=np.float64,
        ),
        metadata={
            "max_fes": 100,
            "algorithm_config": {
                "population_size": 30,
            },
        },
    )


@pytest.fixture
def expected_identity():
    """Expected experiment identity for the sample run."""

    return {
        "algorithm_name": "PSO",
        "benchmark_name": "CEC2017",
        "function_id": 1,
        "dimension": 10,
        "run_id": 1,
        "random_seed": 12345,
        "max_fes": 100,
        "algorithm_config": {
            "population_size": 30,
        },
    }


def test_checkpoint_path_uses_run_id(tmp_path):
    path = checkpoint_path(tmp_path, 1)

    assert path == tmp_path / "run_0001.json"


def test_save_run_checkpoint_creates_json_file(
    tmp_path,
    sample_run,
):
    path = save_run_checkpoint(
        sample_run,
        tmp_path,
    )

    assert path.exists()
    assert path.name == "run_0001.json"

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    assert data["algorithm_name"] == "PSO"
    assert data["benchmark_name"] == "CEC2017"
    assert data["function_id"] == 1
    assert data["dimension"] == 10
    assert data["run_id"] == 1
    assert data["random_seed"] == 12345


def test_load_checkpoint_restores_run_result(
    tmp_path,
    sample_run,
    expected_identity,
):
    path = save_run_checkpoint(
        sample_run,
        tmp_path,
    )

    restored = load_run_checkpoint(
        path,
        expected=expected_identity,
    )

    assert restored is not None

    assert restored.algorithm_name == sample_run.algorithm_name
    assert restored.benchmark_name == sample_run.benchmark_name
    assert restored.function_id == sample_run.function_id
    assert restored.dimension == sample_run.dimension
    assert restored.run_id == sample_run.run_id
    assert restored.random_seed == sample_run.random_seed

    assert restored.best_fitness == sample_run.best_fitness
    assert restored.best_error == sample_run.best_error
    assert restored.n_evaluations == sample_run.n_evaluations
    assert restored.runtime_seconds == sample_run.runtime_seconds

    np.testing.assert_array_equal(
        restored.best_solution,
        sample_run.best_solution,
    )

    np.testing.assert_array_equal(
        restored.history_fes,
        sample_run.history_fes,
    )

    np.testing.assert_array_equal(
        restored.history_best_error,
        sample_run.history_best_error,
    )

    assert restored.metadata == sample_run.metadata


def test_load_missing_checkpoint_returns_none(
    tmp_path,
    expected_identity,
):
    path = tmp_path / "run_0001.json"

    restored = load_run_checkpoint(
        path,
        expected=expected_identity,
    )

    assert restored is None


def test_load_corrupted_json_returns_none(
    tmp_path,
    expected_identity,
):
    path = tmp_path / "run_0001.json"
    path.write_text(
        "{ invalid json",
        encoding="utf-8",
    )

    restored = load_run_checkpoint(
        path,
        expected=expected_identity,
    )

    assert restored is None


def test_load_checkpoint_rejects_wrong_seed(
    tmp_path,
    sample_run,
    expected_identity,
):
    path = save_run_checkpoint(
        sample_run,
        tmp_path,
    )

    wrong_identity = {
        **expected_identity,
        "random_seed": 99999,
    }

    restored = load_run_checkpoint(
        path,
        expected=wrong_identity,
    )

    assert restored is None


def test_load_checkpoint_rejects_wrong_algorithm_config(
    tmp_path,
    sample_run,
    expected_identity,
):
    path = save_run_checkpoint(
        sample_run,
        tmp_path,
    )

    wrong_identity = {
        **expected_identity,
        "algorithm_config": {
            "population_size": 50,
        },
    }

    restored = load_run_checkpoint(
        path,
        expected=wrong_identity,
    )

    assert restored is None


def test_load_checkpoint_rejects_invalid_best_error(
    tmp_path,
    sample_run,
    expected_identity,
):
    path = save_run_checkpoint(
        sample_run,
        tmp_path,
    )

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    data["best_error"] = -1.0

    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    restored = load_run_checkpoint(
        path,
        expected=expected_identity,
    )

    assert restored is None


def test_load_checkpoint_rejects_wrong_solution_dimension(
    tmp_path,
    sample_run,
    expected_identity,
):
    path = save_run_checkpoint(
        sample_run,
        tmp_path,
    )

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    data["best_solution"] = [0.0, 1.0]

    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    restored = load_run_checkpoint(
        path,
        expected=expected_identity,
    )

    assert restored is None
