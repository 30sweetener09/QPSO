import numpy as np
import pytest

from algorithms.ga_qpso import GAQPSO, gaussian_attractors
from algorithms.registry import AlgorithmRegistry
from evaluation.tracking.budget import BudgetEvaluator


class RecordingSphere:
    """Sphere function that records every evaluated batch."""

    dimension = 5
    lower_bound = -5.0
    upper_bound = 5.0
    optimum = 0.0

    def __init__(self):
        self.batches = []

    def evaluate(self, population):
        population = np.asarray(population)
        self.batches.append(population.copy())

        return np.sum(population**2, axis=1)


def run_gaqpso(seed, max_fes=1000, algorithm=None):
    benchmark = RecordingSphere()

    evaluator = BudgetEvaluator(
        benchmark=benchmark,
        max_fes=max_fes,
    )

    if algorithm is None:
        algorithm = GAQPSO()

    algorithm.optimize(
        evaluator,
        np.random.default_rng(seed),
    )

    return evaluator, benchmark


def test_gaqpso_default_config():
    algorithm = GAQPSO()

    assert algorithm.algorithm_name == "GAQPSO"
    assert algorithm.config == {
        "population_size": 30,
        "alpha_start": 1.0,
        "alpha_end": 0.5,
    }


@pytest.mark.parametrize(
    "config",
    [
        {"population_size": 1},
        {"alpha_end": 0},
        {"alpha_start": 0.4, "alpha_end": 0.5},
    ],
)
def test_gaqpso_rejects_invalid_config(config):
    with pytest.raises(ValueError):
        GAQPSO(**config)


@pytest.mark.parametrize(
    "max_fes",
    [1, 29, 30, 31, 100, 1000],
)
def test_gaqpso_uses_exact_fes_budget(max_fes):
    evaluator, _ = run_gaqpso(seed=42, max_fes=max_fes)

    assert evaluator.n_evaluations == max_fes


def test_gaqpso_respects_bounds():
    _, benchmark = run_gaqpso(seed=42, max_fes=3000)
    evaluated = np.vstack(benchmark.batches)

    assert evaluated.min() >= -5.0
    assert evaluated.max() <= 5.0


def test_gaqpso_is_reproducible():
    first, _ = run_gaqpso(seed=42)
    second, _ = run_gaqpso(seed=42)
    other, _ = run_gaqpso(seed=43)

    np.testing.assert_array_equal(
        first.best_solution,
        second.best_solution,
    )

    assert first.best_fitness != other.best_fitness


def test_gaqpso_instance_keeps_no_run_state():
    algorithm = GAQPSO()

    first, _ = run_gaqpso(seed=7, algorithm=algorithm)
    second, _ = run_gaqpso(seed=7, algorithm=algorithm)

    assert first.best_fitness == second.best_fitness


def test_gaqpso_optimizes_sphere():
    evaluator, _ = run_gaqpso(seed=42, max_fes=10000)

    assert evaluator.best_fitness < 1e-4


def test_gaqpso_is_registered():
    assert AlgorithmRegistry.get("GAQPSO") is GAQPSO
    assert isinstance(AlgorithmRegistry.create("GAQPSO".lower()), GAQPSO)


def test_gaussian_attractors_have_the_mean_and_std_of_eq_15():
    n = 200_000
    attractors = np.tile([1.0, -2.0], (n, 1))
    pbest = np.tile([0.0, 3.0], (n, 1))
    mbest = np.array([0.5, 1.0])

    samples = gaussian_attractors(
        attractors,
        pbest,
        mbest,
        np.random.default_rng(0),
    )

    np.testing.assert_allclose(samples.mean(axis=0), [1.0, -2.0], atol=0.02)
    np.testing.assert_allclose(samples.std(axis=0), [0.5, 2.0], rtol=0.02)


def test_gaussian_attractors_do_not_move_when_pbest_equals_mbest():
    attractors = np.array([[1.0, 2.0]])
    pbest = np.array([[3.0, 4.0]])

    samples = gaussian_attractors(
        attractors,
        pbest,
        pbest[0],
        np.random.default_rng(0),
    )

    np.testing.assert_array_equal(samples, attractors)
