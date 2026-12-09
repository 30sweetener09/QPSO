import numpy as np
import pytest

from algorithms.clpso import CLPSO
from algorithms.registry import AlgorithmRegistry
from evaluation.tracking.budget import BudgetEvaluator


class RecordingSphere:
    """Sphere function that records every evaluated batch."""

    lower_bound = -5.0
    upper_bound = 5.0
    optimum = 0.0

    def __init__(self, dimension=5):
        self.dimension = dimension
        self.batch_sizes = []
        self.min_seen = np.inf
        self.max_seen = -np.inf

    def evaluate(self, population):
        population = np.asarray(population)

        self.batch_sizes.append(len(population))
        self.min_seen = min(self.min_seen, float(population.min()))
        self.max_seen = max(self.max_seen, float(population.max()))

        return np.sum(population**2, axis=1)


def run_clpso(seed, max_fes=1000, dimension=5, algorithm=None):
    benchmark = RecordingSphere(dimension)

    evaluator = BudgetEvaluator(
        benchmark=benchmark,
        max_fes=max_fes,
    )

    if algorithm is None:
        algorithm = CLPSO()

    algorithm.optimize(
        evaluator,
        np.random.default_rng(seed),
    )

    return evaluator, benchmark


def test_clpso_default_config():
    algorithm = CLPSO()

    assert algorithm.algorithm_name == "CLPSO"
    assert algorithm.population_size is None
    assert algorithm.inertia_weight_start == 0.9
    assert algorithm.inertia_weight_end == 0.4
    assert algorithm.acceleration_coefficient == 1.49445
    assert algorithm.refresh_gap == 7
    assert algorithm.velocity_limit_fraction == 0.2


def test_clpso_population_size_follows_dimension():
    assert CLPSO().resolve_population_size(10) == 10
    assert CLPSO().resolve_population_size(30) == 40
    assert CLPSO(population_size=25).resolve_population_size(10) == 25


@pytest.mark.parametrize(
    "config",
    [
        {"population_size": 1},
        {"inertia_weight_start": -0.1},
        {"inertia_weight_end": -0.1},
        {"acceleration_coefficient": -1.0},
        {"refresh_gap": 0},
        {"velocity_limit_fraction": 0.0},
    ],
)
def test_clpso_rejects_invalid_config(config):
    with pytest.raises(ValueError):
        CLPSO(**config)


@pytest.mark.parametrize(
    "max_fes",
    [1, 9, 10, 11, 31, 100, 1000],
)
def test_clpso_uses_exact_fes_budget(max_fes):
    evaluator, _ = run_clpso(seed=42, max_fes=max_fes)

    assert evaluator.n_evaluations == max_fes


def test_clpso_first_batch_is_the_whole_swarm():
    _, small = run_clpso(seed=42, dimension=5)
    _, large = run_clpso(seed=42, dimension=11)

    assert small.batch_sizes[0] == 10
    assert large.batch_sizes[0] == 40


def test_clpso_evaluates_only_points_inside_bounds():
    _, benchmark = run_clpso(seed=42, max_fes=3000)

    assert benchmark.min_seen >= -5.0
    assert benchmark.max_seen <= 5.0


def test_clpso_is_reproducible():
    first, _ = run_clpso(seed=42)
    second, _ = run_clpso(seed=42)

    np.testing.assert_array_equal(
        first.best_solution,
        second.best_solution,
    )

    assert first.best_fitness == second.best_fitness


def test_clpso_instance_keeps_no_run_state():
    algorithm = CLPSO()

    first, _ = run_clpso(seed=7, algorithm=algorithm)
    second, _ = run_clpso(seed=7, algorithm=algorithm)

    assert first.best_fitness == second.best_fitness


def test_clpso_optimizes_sphere():
    evaluator, _ = run_clpso(seed=42, max_fes=5000)

    assert evaluator.best_fitness < 1e-4


def test_clpso_is_registered():
    assert AlgorithmRegistry.get("CLPSO") is CLPSO
    assert isinstance(AlgorithmRegistry.create("clpso"), CLPSO)
