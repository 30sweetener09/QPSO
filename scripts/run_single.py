
import argparse

from algorithms.registry import AlgorithmRegistry
from benchmarks.cec2017 import CEC2017Benchmark
from benchmarks.cec2022 import CEC2022Benchmark
from evaluation.config import CEC2017_CONFIG, CEC2022_CONFIG
from evaluation.execution import run_once
from evaluation.reporting import export_runs_csv


BENCHMARKS = {
    "cec2017": (CEC2017Benchmark, CEC2017_CONFIG),
    "cec2022": (CEC2022Benchmark, CEC2022_CONFIG),
}


def build_algorithm(args):
    """Create an algorithm instance from CLI arguments."""

    if args.algorithm.lower() == "pso":
        return AlgorithmRegistry.create(
            "PSO",
            population_size=args.population_size,
            inertia_weight=args.inertia_weight,
            cognitive_coefficient=args.cognitive_coefficient,
            social_coefficient=args.social_coefficient,
        )

    raise ValueError(
        f"Unsupported algorithm: {args.algorithm}"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run one optimization experiment."
    )

    parser.add_argument(
        "--algorithm",
        choices=["PSO"],
        default="PSO",
    )
    parser.add_argument(
        "--benchmark",
        choices=["cec2017", "cec2022"],
        required=True,
    )
    parser.add_argument(
        "--function",
        type=int,
        required=True,
    )
    parser.add_argument(
        "--dimension",
        type=int,
        required=True,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--max-fes",
        type=int,
        default=None,
        help="Override the benchmark's default FES budget.",
    )

    # PSO parameters
    parser.add_argument("--population-size", type=int, default=30)
    parser.add_argument("--inertia-weight", type=float, default=0.7)
    parser.add_argument(
        "--cognitive-coefficient",
        type=float,
        default=1.5,
    )
    parser.add_argument(
        "--social-coefficient",
        type=float,
        default=1.5,
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to export the run result as CSV.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    benchmark_class, benchmark_config = BENCHMARKS[
        args.benchmark
    ]

    if not benchmark_config.is_function_supported(args.function):
        raise ValueError(
            f"F{args.function} is not supported by "
            f"{benchmark_config.benchmark_name}."
        )

    if args.dimension not in benchmark_config.dimensions:
        raise ValueError(
            f"Dimension {args.dimension} is not supported by "
            f"{benchmark_config.benchmark_name}."
        )

    max_fes = (
        args.max_fes
        if args.max_fes is not None
        else benchmark_config.get_max_fes(args.dimension)
    )

    if max_fes <= 0:
        raise ValueError("--max-fes must be positive.")

    benchmark = benchmark_class(
        function_id=args.function,
        dimension=args.dimension,
    )

    algorithm = build_algorithm(args)

    result = run_once(
        algorithm=algorithm,
        benchmark=benchmark,
        benchmark_name=benchmark_config.benchmark_name,
        function_id=args.function,
        dimension=args.dimension,
        max_fes=max_fes,
        run_id=1,
        random_seed=args.seed,
    )

    print("\n========== RUN RESULT ==========")
    print(f"Algorithm:  {result.algorithm_name}")
    print(f"Benchmark:  {result.benchmark_name}")
    print(f"Function:   F{result.function_id}")
    print(f"Dimension:  {result.dimension}")
    print(f"Seed:       {result.random_seed}")
    print(f"FES:        {result.n_evaluations}/{max_fes}")
    print(f"Best fitness: {result.best_fitness:.12e}")
    print(f"Best error:   {result.best_error:.12e}")
    print(f"Runtime:      {result.runtime_seconds:.6f} seconds")

    if args.output:
        export_runs_csv([result], args.output)
        print(f"\nRun result exported to: {args.output}")


if __name__ == "__main__":
    main()
