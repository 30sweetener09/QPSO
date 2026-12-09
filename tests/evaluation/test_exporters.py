
import csv
import json

import numpy as np
import pytest

from evaluation.results.result import RunResult
from evaluation.execution.experiment import ExperimentResult
from evaluation.analysis.statistics import StatisticsResult
from evaluation.analysis.convergence import ConvergenceResult
from evaluation.results.metadata import ExperimentMetadata

from evaluation.reporting.exporters import (
    export_runs_csv,
    export_statistics_csv,
    export_convergence_csv,
    export_experiment_json,
    export_experiment,
)


@pytest.fixture
def sample_runs():
    """Create sample independent run results."""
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


# --------------------------------------------------
# Runs CSV
# --------------------------------------------------

def test_export_runs_csv(tmp_path, sample_runs):
    output_path = tmp_path / "runs.csv"

    export_runs_csv(sample_runs, output_path)

    assert output_path.exists()

    with output_path.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    assert len(rows) == 3
    assert "algorithm_name" in reader.fieldnames
    assert "best_fitness" in reader.fieldnames
    assert rows[0]["algorithm_name"] == "DE"


# --------------------------------------------------
# Statistics CSV
# --------------------------------------------------

def test_export_statistics_csv(tmp_path, sample_statistics):
    output_path = tmp_path / "statistics.csv"

    export_statistics_csv(sample_statistics, output_path)

    assert output_path.exists()

    with output_path.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    assert len(rows) == 1
    assert float(rows[0]["best"]) == 1.0
    assert float(rows[0]["mean"]) == 2.0


# --------------------------------------------------
# Convergence CSV
# --------------------------------------------------

def test_export_convergence_csv(
    tmp_path,
    sample_convergence,
):
    output_path = tmp_path / "convergence.csv"

    export_convergence_csv(sample_convergence, output_path)

    assert output_path.exists()

    with output_path.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    assert len(rows) == len(sample_convergence.fes)
    assert int(rows[-1]["fes"]) == 100


# --------------------------------------------------
# Experiment JSON
# --------------------------------------------------

def test_export_experiment_json(
    tmp_path,
    sample_experiment,
):
    output_path = tmp_path / "experiment.json"

    export_experiment_json(sample_experiment, output_path)

    assert output_path.exists()

    with output_path.open(encoding="utf-8") as file:
        data = json.load(file)

    assert data["algorithm_name"] == "DE"
    assert data["benchmark_name"] == "CEC2017"
    assert data["function_id"] == 1
    assert len(data["runs"]) == 3


def test_export_experiment_json_with_solutions(
    tmp_path,
    sample_experiment,
):
    output_path = tmp_path / "experiment.json"

    export_experiment_json(
        sample_experiment,
        output_path,
        include_solutions=True,
    )

    with output_path.open(encoding="utf-8") as file:
        data = json.load(file)

    assert "best_solution" in data["runs"][0]
    assert len(data["runs"][0]["best_solution"]) == 10


# --------------------------------------------------
# NumPy metadata serialization
# --------------------------------------------------

def test_export_numpy_metadata(
    tmp_path,
    sample_experiment,
):
    sample_experiment.runs[0].metadata = {
        "population_size": np.int64(30),
        "mutation_factor": np.float64(0.5),
        "enabled": np.bool_(True),
        "values": np.array([1, 2, 3]),
    }

    output_path = tmp_path / "experiment.json"

    export_experiment_json(sample_experiment, output_path)

    with output_path.open(encoding="utf-8") as file:
        data = json.load(file)

    metadata = data["runs"][0]["metadata"]

    assert metadata["population_size"] == 30
    assert metadata["mutation_factor"] == 0.5
    assert metadata["enabled"] is True
    assert metadata["values"] == [1, 2, 3]


# --------------------------------------------------
# Export directory
# --------------------------------------------------

def test_export_experiment_creates_directory(
    tmp_path,
    sample_experiment,
):
    output_dir = tmp_path / "new" / "experiment"

    export_experiment(
        sample_experiment,
        output_dir,
    )

    assert output_dir.exists()
    assert (output_dir / "runs.csv").exists()
    assert (output_dir / "statistics.csv").exists()
    assert (output_dir / "convergence.csv").exists()
    assert (output_dir / "experiment.json").exists()


# --------------------------------------------------
# Existing files and overwrite
# --------------------------------------------------

def test_export_experiment_raises_if_files_exist(
    tmp_path,
    sample_experiment,
):
    output_dir = tmp_path / "experiment"
    output_dir.mkdir()

    existing_file = output_dir / "runs.csv"
    existing_file.write_text("old data", encoding="utf-8")

    with pytest.raises(FileExistsError):
        export_experiment(
            sample_experiment,
            output_dir,
        )


def test_export_experiment_overwrite(
    tmp_path,
    sample_experiment,
):
    output_dir = tmp_path / "experiment"
    output_dir.mkdir()

    existing_file = output_dir / "runs.csv"
    existing_file.write_text("old data", encoding="utf-8")

    export_experiment(
        sample_experiment,
        output_dir,
        overwrite=True,
    )

    with existing_file.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    assert len(rows) == 3
    assert rows[0]["algorithm_name"] == "DE"

def test_export_json_contains_metadata(
    sample_experiment,
    tmp_path,
):
    output_path = tmp_path / "experiment.json"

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

    export_experiment_json(
        sample_experiment,
        output_path,
    )

    with output_path.open(encoding="utf-8") as file:
        data = json.load(file)

    assert data["metadata"] is not None
    assert data["metadata"]["base_seed"] == 42
    assert data["metadata"]["num_runs"] == 3
    assert data["metadata"]["algorithm_config"]["population_size"] == 30


def test_export_json_without_metadata(
    sample_experiment,
    tmp_path,
):
    output_path = tmp_path / "experiment.json"
    sample_experiment.metadata = None

    export_experiment_json(
        sample_experiment,
        output_path,
    )

    with output_path.open(encoding="utf-8") as file:
        data = json.load(file)

    assert data["metadata"] is None