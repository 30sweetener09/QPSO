import numpy as np
import pytest

from algorithms.dms_pso import DMSPSO
from algorithms.registry import AlgorithmRegistry
from evaluation.tracking.budget import BudgetEvaluator


class RecordingSphere:
    """Sphere function that records every evaluated batch."""

    dimension = 5
    lower_bound = -5.0
    upper_bound = 5.0
    optimum = 0.0

    def __init__(self):
        self.batch_sizes = []
        self.min_seen = np.inf
        self.max_seen = -np.inf

    def evaluate(self, population):
        population = np.asarray(population)

        self.batch_sizes.append(len(population))
        self.min_seen = min(self.min_seen, float(population.min()))
        self.max_seen = max(self.max_seen, float(population.max()))

        return np.sum(population**2, axis=1)


def run_dms_pso(seed, max_fes=1000, algorithm=None):
    benchmark = RecordingSphere()

    evaluator = BudgetEvaluator(
        benchmark=benchmark,
        max_fes=max_fes,
    )

    if algorithm is None:
        algorithm = DMSPSO()

    algorithm.optimize(
        evaluator,
        np.random.default_rng(seed),
    )

    return evaluator, benchmark


def test_dms_pso_default_config():
    algorithm = DMSPSO()

    assert algorithm.algorithm_name == "DMS-PSO"
    assert algorithm.n_subswarms == 10
    assert algorithm.subswarm_size == 3
    assert algorithm.population_size == 30
    assert algorithm.regroup_period == 5
    assert algorithm.inertia_weight == 0.729
    assert algorithm.cognitive_coefficient == 1.49445
    assert algorithm.social_coefficient == 1.49445
    assert algorithm.velocity_limit_fraction == 0.2
    assert algorithm.global_phase_fraction == 0.1


@pytest.mark.parametrize(
    "config",
    [
        {"n_subswarms": 0},
        {"subswarm_size": 0},
        {"regroup_period": 0},
        {"inertia_weight": -0.1},
        {"cognitive_coefficient": -1.0},
        {"social_coefficient": -1.0},
        {"velocity_limit_fraction": 0.0},
        {"global_phase_fraction": -0.1},
        {"global_phase_fraction": 1.1},
    ],
)
def test_dms_pso_rejects_invalid_config(config):
    with pytest.raises(ValueError):
        DMSPSO(**config)


@pytest.mark.parametrize(
    "max_fes",
    [1, 29, 30, 31, 100, 1000],
)
def test_dms_pso_uses_exact_fes_budget(max_fes):
    evaluator, _ = run_dms_pso(seed=42, max_fes=max_fes)

    assert evaluator.n_evaluations == max_fes


def test_dms_pso_first_batch_is_the_whole_swarm():
    _, benchmark = run_dms_pso(seed=42)

    assert benchmark.batch_sizes[0] == 30


def test_dms_pso_respects_bounds():
    _, benchmark = run_dms_pso(seed=42, max_fes=3000)

    assert benchmark.min_seen >= -5.0
    assert benchmark.max_seen <= 5.0


def test_dms_pso_is_reproducible():
    first, _ = run_dms_pso(seed=42)
    second, _ = run_dms_pso(seed=42)

    np.testing.assert_array_equal(
        first.best_solution,
        second.best_solution,
    )

    assert first.best_fitness == second.best_fitness


def test_dms_pso_instance_keeps_no_run_state():
    algorithm = DMSPSO()

    first, _ = run_dms_pso(seed=7, algorithm=algorithm)
    second, _ = run_dms_pso(seed=7, algorithm=algorithm)

    assert first.best_fitness == second.best_fitness


def test_dms_pso_optimizes_sphere():
    evaluator, _ = run_dms_pso(seed=42, max_fes=5000)

    assert evaluator.best_fitness < 1e-4


def test_dms_pso_is_registered():
    assert AlgorithmRegistry.get("DMS-PSO") is DMSPSO
    assert isinstance(AlgorithmRegistry.create("dms-pso"), DMSPSO)
