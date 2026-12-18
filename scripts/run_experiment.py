
import argparse
from pathlib import Path

from algorithms.registry import AlgorithmRegistry
from benchmarks.cec2017 import CEC2017Benchmark
from benchmarks.cec2022 import CEC2022Benchmark
from evaluation.config import (
    ExperimentConfig,
    CEC2017_CONFIG,
    CEC2022_CONFIG,
)
from evaluation.execution import run_suite
from evaluation.reporting import (
    export_experiment_json,
    export_runs_csv,
    export_statistics_csv,
    export_convergence_csv,
)


BENCHMARKS = {
    "cec2017": (CEC2017Benchmark, CEC2017_CONFIG),
    "cec2022": (CEC2022Benchmark, CEC2022_CONFIG),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run one algorithm on a complete CEC benchmark suite."
    )

    parser.add_argument(
        "--algorithm",
        type=str.upper,
        choices=AlgorithmRegistry.names(),
        default="PSO",
    )
    parser.add_argument(
        "--benchmark",
        choices=BENCHMARKS.keys(),
        required=True,
    )
    parser.add_argument(
        "--functions",
        type=int,
        nargs="+",
        default=None,
        help="Function IDs. Defaults to all supported functions.",
    )
    parser.add_argument(
        "--dimensions",
        type=int,
        nargs="+",
        default=None,
        help="Dimensions. Defaults to all supported dimensions.",
    )
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--max-fes",
        type=int,
        default=None,
        help="Override FES budget for selected dimensions.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/results"),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("experiments/checkpoints"),
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume completed runs from checkpoints (default: enabled).",
    )

    # PSO parameters
    parser.add_argument("--population-size", type=int, default=30)
    parser.add_argument("--inertia-weight", type=float, default=0.7)
    parser.add_argument("--cognitive-coefficient", type=float, default=1.5)
    parser.add_argument("--social-coefficient", type=float, default=1.5)

    return parser.parse_args()


def build_algorithm_factory(args):
    config = {}
    if args.algorithm == "PSO":
        config = dict(
            population_size=args.population_size,
            inertia_weight=args.inertia_weight,
            cognitive_coefficient=args.cognitive_coefficient,
            social_coefficient=args.social_coefficient,
        )
    return lambda: AlgorithmRegistry.create(args.algorithm, **config)


def build_experiment_config(args, base_config):
    function_ids = (
        base_config.function_ids
        if args.functions is None
        else tuple(sorted(set(args.functions)))
    )
    dimensions = (
        base_config.dimensions
        if args.dimensions is None
        else tuple(sorted(set(args.dimensions)))
    )

    invalid_functions = set(function_ids) - set(base_config.function_ids)
    invalid_dimensions = set(dimensions) - set(base_config.dimensions)

    if invalid_functions:
        raise ValueError(
            f"Unsupported functions: {sorted(invalid_functions)}"
        )

    if invalid_dimensions:
        raise ValueError(
            f"Unsupported dimensions: {sorted(invalid_dimensions)}"
        )

    if args.runs is not None and args.runs < 1:
        raise ValueError("--runs must be at least 1.")

    if args.seed is not None and args.seed < 0:
        raise ValueError("--seed must be non-negative.")

    if args.max_fes is not None and args.max_fes < 1:
        raise ValueError("--max-fes must be positive.")

    max_fes_by_dimension = {
        dimension: (
            args.max_fes
            if args.max_fes is not None
            else base_config.get_max_fes(dimension)
        )
        for dimension in dimensions
    }

    return ExperimentConfig(
        benchmark_name=base_config.benchmark_name,
        function_ids=tuple(function_ids),
        dimensions=tuple(dimensions),
        num_runs=(
            args.runs if args.runs is not None
            else base_config.num_runs
        ),
        base_seed=(
            args.seed if args.seed is not None
            else base_config.base_seed
        ),
        max_fes_by_dimension=max_fes_by_dimension,
    )


def build_benchmarks(benchmark_class, config):
    return [
        benchmark_class(
            function_id=function_id,
            dimension=dimension,
        )
        for dimension in config.dimensions
        for function_id in config.function_ids
    ]


def save_result(result, output_dir: Path):
    experiment_dir = (
        output_dir
        / result.benchmark_name.lower()
        / result.algorithm_name.lower()
        / f"F{result.function_id}_D{result.dimension}"
    )
    experiment_dir.mkdir(parents=True, exist_ok=True)

    export_experiment_json(
        result,
        experiment_dir / "experiment.json",
    )
    export_runs_csv(
        result.runs,
        experiment_dir / "runs.csv",
    )
    export_statistics_csv(
        result.statistics,
        experiment_dir / "statistics.csv",
    )
    export_convergence_csv(
        result.convergence,
        experiment_dir / "convergence.csv",
    )

    print(
        f"Completed {result.benchmark_name} "
        f"F{result.function_id}, D={result.dimension}",
        flush=True,
    )
    print(
        f"  Best: {result.statistics.best:.8e} | "
        f"Mean: {result.statistics.mean:.8e} | "
        f"Std: {result.statistics.std:.8e}",
        flush=True,
    )


def main():
    args = parse_args()

    benchmark_class, base_config = BENCHMARKS[args.benchmark]
    config = build_experiment_config(args, base_config)

    algorithm_factory = build_algorithm_factory(args)
    benchmarks = build_benchmarks(benchmark_class, config)

    total = len(benchmarks)

    print("\n========== EXPERIMENT CONFIGURATION ==========")
    print(f"Algorithm:     {args.algorithm}")
    print(f"Benchmark:     {config.benchmark_name}")
    print(f"Functions:     {config.function_ids}")
    print(f"Dimensions:    {config.dimensions}")
    print(f"Runs/problem:  {config.num_runs}")
    print(f"Base seed:     {config.base_seed}")
    print(f"FES budgets:   {dict(config.max_fes_by_dimension)}")
    print(f"Resume:        {args.resume}")
    print(f"Total problems: {total}")

    results = run_suite(
        algorithm_factory=algorithm_factory,
        benchmarks=benchmarks,
        config=config,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
        on_result=lambda result: save_result(result, args.output_dir),
    )

    print("\n========== EXPERIMENT SUITE COMPLETED ==========")
    print(f"Results:     {args.output_dir.resolve()}")
    print(f"Checkpoints: {args.checkpoint_dir.resolve()}")


if __name__ == "__main__":
    main()
