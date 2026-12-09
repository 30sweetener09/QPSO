
from collections.abc import Callable, Sequence
from pathlib import Path

from algorithms.base import Algorithm
from benchmarks.base import Benchmark

from evaluation.config.experiment_config import ExperimentConfig
from evaluation.execution.experiment import (
    ExperimentResult,
    run_experiment,
)


AlgorithmFactory = Callable[[], Algorithm]
ResultCallback = Callable[[ExperimentResult], None]


def run_suite(
    algorithm_factory: AlgorithmFactory,
    benchmarks: Sequence[Benchmark],
    *,
    config: ExperimentConfig,
    checkpoint_dir: str | Path | None = None,
    resume: bool = True,
    on_result: ResultCallback | None = None,
) -> list[ExperimentResult]:
    """Run one algorithm across multiple benchmark problems."""

    results: list[ExperimentResult] = []

    checkpoint_root = (
        Path(checkpoint_dir)
        if checkpoint_dir is not None
        else None
    )

    prototype = algorithm_factory()

    if not isinstance(prototype, Algorithm):
        raise TypeError(
            "algorithm_factory must return an Algorithm instance."
        )

    algorithm_name = prototype.algorithm_name

    expected_problems = {
        (function_id, dimension)
        for dimension in config.dimensions
        for function_id in config.function_ids
    }

    actual_problems = [
        (benchmark.function_id, benchmark.dimension)
        for benchmark in benchmarks
    ]

    if len(actual_problems) != len(set(actual_problems)):
        raise ValueError("Duplicate benchmark problems were provided.")

    if set(actual_problems) != expected_problems:
        raise ValueError(
            "The supplied benchmarks do not match the experiment config. "
            f"Missing: {sorted(expected_problems - set(actual_problems))}; "
            f"Extra: {sorted(set(actual_problems) - expected_problems)}"
        )

    for index, benchmark in enumerate(benchmarks, start=1):
        function_id = benchmark.function_id
        dimension = benchmark.dimension

        max_fes = config.get_max_fes(dimension)

        problem_checkpoint_dir = None
        if checkpoint_root is not None:
            problem_checkpoint_dir = (
                checkpoint_root
                / algorithm_name.lower()
                / config.benchmark_name.lower()
                / f"F{function_id}_D{dimension}"
            )

        print(
            f"\n[{index}/{len(benchmarks)}] "
            f"Running F{function_id}, D={dimension}",
            flush=True,
        )

        result = run_experiment(
            algorithm_factory=algorithm_factory,
            benchmark=benchmark,
            benchmark_name=config.benchmark_name,
            function_id=function_id,
            dimension=dimension,
            max_fes=max_fes,
            num_runs=config.num_runs,
            base_seed=config.base_seed,
            checkpoint_dir=problem_checkpoint_dir,
            resume=resume,
        )

        results.append(result)

        if on_result is not None:
            on_result(result)

    return results
