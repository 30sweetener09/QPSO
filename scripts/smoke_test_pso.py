
from algorithms.pso import PSO
from benchmarks.cec2017.loader import CEC2017Benchmark
from evaluation.execution.runner import run_once


def main() -> None:
    benchmark = CEC2017Benchmark(
        function_id=1,
        dimension=30,
    )

    algorithm = PSO(
        population_size=50,
        inertia_weight=0.7,
        cognitive_coefficient=1.5,
        social_coefficient=1.5,
    )

    result = run_once(
        algorithm=algorithm,
        benchmark=benchmark,
        benchmark_name="CEC2017",
        function_id=1,
        dimension=30,
        max_fes=400,
        run_id=0,
        random_seed=42,
    )

    print("\n=== PSO Run Result ===")
    print("Algorithm:", result.algorithm_name)
    print("Benchmark:", result.benchmark_name)
    print("Function:", result.function_id)
    print("Dimension:", result.dimension)
    print("Best fitness:", result.best_fitness)
    print("Best error:", result.best_error)
    print("Evaluations:", result.n_evaluations)
    print("Runtime:", result.runtime_seconds)

    print("\n=== Convergence History ===")

    for fes, error in zip(
        result.history_fes,
        result.history_best_error,
    ):
        print(f"FES={fes:>6} | Best error={error:.8e}")


if __name__ == "__main__":
    main()
