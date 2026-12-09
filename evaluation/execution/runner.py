
from __future__ import annotations

from numbers import Integral
from time import perf_counter

import numpy as np

from algorithms.base import Algorithm
from evaluation.results.result import RunResult
from evaluation.tracking.budget import BudgetEvaluator


def _validate_integer(
    name: str,
    value: int,
    minimum: int,
) -> int:
    """Validate an integer argument and return its normalized value."""

    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")

    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")

    return int(value)


def run_once(
    algorithm: Algorithm,
    benchmark,
    *,
    benchmark_name: str | None = None,
    function_id: int,
    dimension: int,
    max_fes: int,
    run_id: int,
    random_seed: int,
) -> RunResult:
    """
    Execute one independent optimization run.

    Parameters
    ----------
    algorithm:
        Algorithm instance to execute.

    benchmark:
        Benchmark instance providing evaluate() and metadata.

    benchmark_name:
        Optional benchmark name, e.g. "CEC2017".

    function_id:
        Function identifier within the benchmark suite.

    dimension:
        Problem dimension.

    max_fes:
        Maximum number of function evaluations.

    run_id:
        Identifier of this independent run.

    random_seed:
        Seed used to initialize the random generator.

    Returns
    -------
    RunResult
        Result of this independent run.
    """

    if not isinstance(algorithm, Algorithm):
        raise TypeError("algorithm must be an instance of Algorithm.")

    dimension = _validate_integer(
        "dimension",
        dimension,
        minimum=1,
    )

    function_id = _validate_integer(
        "function_id",
        function_id,
        minimum=1,
    )

    max_fes = _validate_integer(
        "max_fes",
        max_fes,
        minimum=1,
    )

    run_id = _validate_integer(
        "run_id",
        run_id,
        minimum=1,
    )

    random_seed = _validate_integer(
        "random_seed",
        random_seed,
        minimum=0,
    )

    # Validate benchmark dimension.
    if dimension != benchmark.dimension:
        raise ValueError(
            f"Requested dimension {dimension}, "
            f"but benchmark dimension is {benchmark.dimension}."
        )

    # Validate benchmark function identifier when available.
    benchmark_function_id = getattr(
        benchmark,
        "function_id",
        None,
    )

    if (
        benchmark_function_id is not None
        and function_id != benchmark_function_id
    ):
        raise ValueError(
            f"Requested function_id {function_id}, "
            f"but benchmark represents F{benchmark_function_id}."
        )

    # Resolve benchmark name.
    if benchmark_name is None:
        benchmark_name = getattr(
            benchmark,
            "benchmark_name",
            benchmark.__class__.__name__,
        )

    if (
        not isinstance(benchmark_name, str)
        or not benchmark_name.strip()
    ):
        raise ValueError(
            "benchmark_name must be a non-empty string."
        )

    benchmark_name = benchmark_name.strip()

    # Validate algorithm name.
    algorithm_name = getattr(
        algorithm,
        "algorithm_name",
        None,
    )

    if (
        not isinstance(algorithm_name, str)
        or not algorithm_name.strip()
    ):
        raise ValueError(
            "algorithm.algorithm_name must be a non-empty string."
        )

    algorithm_name = algorithm_name.strip()

    # Create a fresh evaluator for this run.
    evaluator = BudgetEvaluator(
        benchmark=benchmark,
        max_fes=max_fes,
    )

    # Create an independent random generator.
    rng = np.random.default_rng(random_seed)

    # Measure algorithm runtime.
    start_time = perf_counter()

    algorithm.optimize(
        evaluator=evaluator,
        rng=rng,
    )

    runtime_seconds = perf_counter() - start_time

    # Validate evaluation count.
    if evaluator.n_evaluations == 0:
        raise RuntimeError(
            "Algorithm completed without evaluating "
            "any candidate solution."
        )

    if evaluator.n_evaluations > max_fes:
        raise RuntimeError(
            "Algorithm exceeded the configured FES budget."
        )

    # Validate runtime.
    if (
        not np.isfinite(runtime_seconds)
        or runtime_seconds < 0
    ):
        raise RuntimeError(
            "Algorithm produced an invalid runtime measurement."
        )

    # Validate best solution.
    best_solution = evaluator.best_solution

    if best_solution is None:
        raise RuntimeError(
            "Evaluator did not record a best solution."
        )

    if best_solution.shape != (dimension,):
        raise RuntimeError(
            "Evaluator recorded a best solution with "
            "an unexpected shape."
        )

    if not np.all(np.isfinite(best_solution)):
        raise RuntimeError(
            "Evaluator recorded a non-finite best solution."
        )

    # Validate best fitness and error.
    best_fitness = evaluator.best_fitness
    best_error = evaluator.best_error

    if (
        not np.isfinite(best_fitness)
        or not np.isfinite(best_error)
    ):
        raise RuntimeError(
            "Evaluator recorded non-finite best fitness or error."
        )

    if best_error < 0:
        raise RuntimeError(
            "Evaluator recorded a negative best error."
        )

    # Return the result.
    return RunResult(
        algorithm_name=algorithm_name,
        benchmark_name=benchmark_name,
        function_id=function_id,
        dimension=dimension,
        run_id=run_id,
        random_seed=random_seed,
        best_solution=best_solution,
        best_fitness=best_fitness,
        best_error=best_error,
        n_evaluations=evaluator.n_evaluations,
        runtime_seconds=float(runtime_seconds),
        history_fes=evaluator.history_fes,
        history_best_error=evaluator.history_best_error,
        metadata={
            "algorithm_config": dict(
                getattr(algorithm, "config", {})
            ),
            "max_fes": max_fes,
        },
    )
