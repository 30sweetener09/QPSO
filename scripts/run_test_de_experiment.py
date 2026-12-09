from algorithms.registry import AlgorithmRegistry
from evaluation.execution.experiment import run_experiment

from benchmarks.cec2017.loader import CEC2017Benchmark


def main():
    benchmark = CEC2017Benchmark(
        function_id=1,
        dimension=10,
    )

    result = run_experiment(
        algorithm_factory=lambda: AlgorithmRegistry.create(
            "DE",
            population_size=30,
            mutation_factor=0.5,
            crossover_rate=0.9,
        ),
        benchmark=benchmark,
        benchmark_name="CEC2017",
        function_id=1,
        dimension=10,
        max_fes=100,
        num_runs=3,
        base_seed=42,
    )

    print(f"Algorithm: {result.algorithm_name}")
    print(f"Benchmark: {result.benchmark_name}")
    print(f"Function: F{result.function_id}")
    print(f"Dimension: {result.dimension}")
    print(f"Number of runs: {len(result.runs)}")

    for run in result.runs:
        print(
            f"Run {run.run_id}: "
            f"Best fitness = {run.best_fitness:.8e}, "
            f"FES = {run.n_evaluations}"
        )

    print("\nStatistics:")
    print(result.statistics)


if __name__ == "__main__":
    main()