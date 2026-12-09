
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path

import numpy as np

from algorithms.base import Algorithm

from evaluation.analysis.convergence import (
    ConvergenceResult,
    calculate_convergence,
)

from evaluation.analysis.statistics import (
    StatisticsResult,
    calculate_statistics,
)

from evaluation.results.benchmark_metadata import (
    build_benchmark_config,
)

from evaluation.execution.runner import run_once
from evaluation.results.metadata import ExperimentMetadata
from evaluation.results.result import RunResult

from evaluation.tracking.checkpoint import (
    checkpoint_path,
    load_run_checkpoint,
    save_run_checkpoint,
)
from evaluation.results.fingerprint import build_fingerprint
from evaluation.results.environment import collect_environment_metadata

@dataclass
class ExperimentResult:
    """Results of multiple independent runs for one benchmark problem."""

    algorithm_name: str
    benchmark_name: str
    function_id: int
    dimension: int
    max_fes: int

    runs: list[RunResult]
    statistics: StatisticsResult
    convergence: ConvergenceResult

    metadata: ExperimentMetadata | None = None


AlgorithmFactory = Callable[[], Algorithm]


def _validate_positive_integer(
    name: str,
    value: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")

    if value < 1:
        raise ValueError(f"{name} must be at least 1.")

    return int(value)


def run_experiment(
    algorithm_factory: AlgorithmFactory,
    benchmark,
    *,
    benchmark_name: str,
    function_id: int,
    dimension: int,
    max_fes: int,
    num_runs: int = 30,
    base_seed: int = 42,
    checkpoint_dir: str | Path | None = None,
    resume: bool = True,
) -> ExperimentResult:
    """
    Run multiple independent optimization trials.

    If checkpoint_dir is provided:
        - Save every completed run.
        - Reuse valid checkpoints when resume=True.
        - Recompute missing or invalid runs.

    Resume is performed between independent runs.
    It does not restore an interrupted algorithm's internal state.
    """

    num_runs = _validate_positive_integer(
        "num_runs",
        num_runs,
    )

    max_fes = _validate_positive_integer(
        "max_fes",
        max_fes,
    )

    dimension = _validate_positive_integer(
        "dimension",
        dimension,
    )

    function_id = _validate_positive_integer(
        "function_id",
        function_id,
    )

    if (
        isinstance(base_seed, bool)
        or not isinstance(base_seed, Integral)
    ):
        raise TypeError("base_seed must be an integer.")

    if base_seed < 0:
        raise ValueError("base_seed must be non-negative.")

    base_seed = int(base_seed)

    if not isinstance(resume, bool):
        raise TypeError("resume must be a boolean.")

    if (
        not isinstance(benchmark_name, str)
        or not benchmark_name.strip()
    ):
        raise ValueError(
            "benchmark_name must be a non-empty string."
        )

    benchmark_name = benchmark_name.strip()

    if benchmark.dimension != dimension:
        raise ValueError(
            f"Requested dimension {dimension}, "
            f"but benchmark dimension is {benchmark.dimension}."
        )

    benchmark_function_id = getattr(
        benchmark,
        "function_id",
        None,
    )

    if (
        benchmark_function_id is not None
        and benchmark_function_id != function_id
    ):
        raise ValueError(
            f"Requested function F{function_id}, "
            f"but benchmark represents F{benchmark_function_id}."
        )

    # Create one prototype to identify the algorithm
    # and obtain its configuration.
    prototype = algorithm_factory()

    if not isinstance(prototype, Algorithm):
        raise TypeError(
            "algorithm_factory must return an Algorithm instance."
        )

    algorithm_name = prototype.algorithm_name

    if (
        not isinstance(algorithm_name, str)
        or not algorithm_name.strip()
    ):
        raise ValueError(
            "algorithm_name must be a non-empty string."
        )

    algorithm_name = algorithm_name.strip()

    algorithm_config = deepcopy(
        getattr(prototype, "config", {})
    )

    checkpoint_root = (
        Path(checkpoint_dir)
        if checkpoint_dir is not None
        else None
    )

    # Generate deterministic seeds for all run IDs.
    seed_sequence = np.random.SeedSequence(base_seed)
    child_seeds = seed_sequence.spawn(num_runs)

    runs: list[RunResult] = []

    # The prototype can be reused for the first actual run.
    prototype_available = True

    for run_id, child_seed in enumerate(
        child_seeds,
        start=1,
    ):
        random_seed = int(
            child_seed.generate_state(
                1,
                dtype=np.uint32,
            )[0]
        )

        expected = {
            "algorithm_name": algorithm_name,
            "benchmark_name": benchmark_name,
            "function_id": function_id,
            "dimension": dimension,
            "run_id": run_id,
            "random_seed": random_seed,
            "max_fes": max_fes,
            "algorithm_config": algorithm_config,
        }

        # 1. Try to restore an existing run.
        saved_run = None

        if checkpoint_root is not None and resume:
            saved_run = load_run_checkpoint(
                checkpoint_path(
                    checkpoint_root,
                    run_id,
                ),
                expected=expected,
            )

        if saved_run is not None:
            runs.append(saved_run)
            continue

        # 2. Create a fresh algorithm instance.
        if prototype_available:
            algorithm = prototype
            prototype_available = False
        else:
            algorithm = algorithm_factory()

        if not isinstance(algorithm, Algorithm):
            raise TypeError(
                "algorithm_factory must return an Algorithm instance."
            )

        if algorithm.algorithm_name != algorithm_name:
            raise ValueError(
                "algorithm_factory returned inconsistent algorithm names."
            )

        current_config = getattr(
            algorithm,
            "config",
            {},
        )

        if current_config != algorithm_config:
            raise ValueError(
                "algorithm_factory returned inconsistent configurations."
            )

        # 3. Execute one independent run.
        run_result = run_once(
            algorithm,
            benchmark,
            benchmark_name=benchmark_name,
            function_id=function_id,
            dimension=dimension,
            max_fes=max_fes,
            run_id=run_id,
            random_seed=random_seed,
        )

        # 4. Save immediately after successful completion.
        if checkpoint_root is not None:
            run_result.metadata = {
                **(run_result.metadata or {}),
                "max_fes": max_fes,
                "algorithm_config": algorithm_config,
            }

            save_run_checkpoint(
                run_result,
                checkpoint_root,
            )

        runs.append(run_result)

    # Ensure a deterministic run order.
    runs.sort(
        key=lambda item: item.run_id
    )

    if len(runs) != num_runs:
        raise RuntimeError(
            f"Expected {num_runs} runs, but obtained {len(runs)}."
        )

    # 5. Recalculate aggregate results from all runs.
    statistics: StatisticsResult = calculate_statistics(runs)

    convergence: ConvergenceResult = calculate_convergence(runs)
    
    benchmark_config = build_benchmark_config(
        benchmark,
        benchmark_name=benchmark_name,
        function_id=function_id,
        dimension=dimension,
        max_fes=max_fes,
        error_threshold=1e-8,
    )

    # Build the complete experiment configuration.
    fingerprint_config = {
        "algorithm_name": algorithm_name,
        "algorithm_config": algorithm_config,
        "benchmark_config": benchmark_config,
        "base_seed": base_seed,
        "num_runs": num_runs,
    }

    config_fingerprint = build_fingerprint(
        fingerprint_config
    )

    # Collect execution environment information.
    environment_config = collect_environment_metadata()

    metadata = ExperimentMetadata(
        base_seed=base_seed,
        num_runs=num_runs,
        algorithm_config=algorithm_config,
        benchmark_config=benchmark_config,
        config_fingerprint=config_fingerprint,
        created_at=datetime.now(timezone.utc).isoformat(),
        python_version=environment_config["python_version"],
        numpy_version=environment_config["numpy_version"],
        environment_config=environment_config,
    )


    return ExperimentResult(
        algorithm_name=algorithm_name,
        benchmark_name=benchmark_name,
        function_id=function_id,
        dimension=dimension,
        max_fes=max_fes,
        runs=runs,
        statistics=statistics,
        convergence=convergence,
        metadata=metadata,
    )
