
import json
import numpy as np
import pytest

from evaluation.reporting.existence import (
    ExperimentStatus,
    check_experiment_output,
)
from evaluation.reporting.exporters import export_experiment
from evaluation.results.metadata import ExperimentMetadata

from evaluation.results.result import RunResult
from evaluation.execution.experiment import ExperimentResult
from evaluation.analysis.statistics import StatisticsResult
from evaluation.analysis.convergence import ConvergenceResult


@pytest.fixture
def sample_runs():
    return [
        RunResult(
            algorithm_name="DE",
            benchmark_name="CEC2017",
            function_id=1,
            dimension=10,
            run_id=i,
            random_seed=100 + i,
            best_solution=np.zeros(10),
            best_fitness=float(i),
            best_error=float(i),
            n_evaluations=100,
            runtime_seconds=0.5,
            history_fes=np.array([10, 50, 100]),
            history_best_error=np.array([10.0, 5.0, 1.0]),
            metadata={"population_size": 30},
        )
        for i in range(1, 4)
    ]


@pytest.fixture
def sample_statistics():
    return StatisticsResult(
        algorithm_name="DE",
        benchmark_name="CEC2017",
        function_id=1,
        dimension=10,
        number_of_runs=3,
        best=1.0,
        worst=3.0,
        mean=2.0,
        std=1.0,
        median=2.0,
        q1=1.5,
        q3=2.5,
        success_rate=0.0,
    )


@pytest.fixture
def sample_convergence():
    return ConvergenceResult(
        algorithm_name="DE",
        benchmark_name="CEC2017",
        function_id=1,
        dimension=10,
        fes=np.array([10, 50, 100]),
        median_error=np.array([10.0, 5.0, 1.0]),
        q1_error=np.array([8.0, 4.0, 0.8]),
        q3_error=np.array([12.0, 6.0, 1.2]),
        median_log_error=np.array([10.0, 5.0, 1.0]),
        q1_log_error=np.array([8.0, 4.0, 0.8]),
        q3_log_error=np.array([12.0, 6.0, 1.2]),
    )


@pytest.fixture
def sample_experiment(
    sample_runs,
    sample_statistics,
    sample_convergence,
):
    return ExperimentResult(
        algorithm_name="DE",
        benchmark_name="CEC2017",
        function_id=1,
        dimension=10,
        max_fes=100,
        runs=sample_runs,
        statistics=sample_statistics,
        convergence=sample_convergence,
    )

@pytest.fixture
def configured_experiment(sample_experiment):
    sample_experiment.metadata = ExperimentMetadata(
        base_seed=42,
        num_runs=3,
        algorithm_config={
            "population_size": 30,
            "mutation_factor": 0.5,
            "crossover_rate": 0.9,
        },
        benchmark_config={},
        created_at="2026-12-08T00:00:00+00:00",
        python_version="3.13.13",
        numpy_version="2.5.5",
    )
    return sample_experiment


def test_check_nonexistent_experiment(tmp_path):
    output_dir = tmp_path / "not_found"

    result = check_experiment_output(output_dir)

    assert result.status == ExperimentStatus.NOT_FOUND


def test_check_completed_experiment(
    tmp_path,
    configured_experiment,
):
    output_dir = tmp_path / "experiment"

    export_experiment(
        configured_experiment,
        output_dir,
    )

    result = check_experiment_output(output_dir)

    assert result.status == ExperimentStatus.COMPLETED


def test_check_incomplete_experiment(tmp_path):
    output_dir = tmp_path / "experiment"
    output_dir.mkdir()

    (output_dir / "runs.csv").write_text(
        "algorithm_name\nDE\n",
        encoding="utf-8",
    )

    result = check_experiment_output(output_dir)

    assert result.status == ExperimentStatus.INCOMPLETE


def test_check_corrupted_json(tmp_path):
    output_dir = tmp_path / "experiment"
    output_dir.mkdir()

    for filename in (
        "runs.csv",
        "statistics.csv",
        "convergence.csv",
    ):
        (output_dir / filename).write_text(
            "data\n",
            encoding="utf-8",
        )

    (output_dir / "experiment.json").write_text(
        "{invalid json",
        encoding="utf-8",
    )

    result = check_experiment_output(output_dir)

    assert result.status == ExperimentStatus.INCOMPLETE


def test_check_matching_experiment(
    tmp_path,
    configured_experiment,
):
    output_dir = tmp_path / "experiment"

    export_experiment(
        configured_experiment,
        output_dir,
    )

    result = check_experiment_output(
        output_dir,
        expected_experiment=configured_experiment,
    )

    assert result.status == ExperimentStatus.COMPLETED


def test_check_mismatched_experiment(
    tmp_path,
    configured_experiment,
):
    output_dir = tmp_path / "experiment"

    export_experiment(
        configured_experiment,
        output_dir,
    )

    configured_experiment.metadata.base_seed = 123

    result = check_experiment_output(
        output_dir,
        expected_experiment=configured_experiment,
    )

    assert result.status == ExperimentStatus.MISMATCH
