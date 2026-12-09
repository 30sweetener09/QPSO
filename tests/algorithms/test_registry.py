
import pytest

from algorithms.base import Algorithm
from algorithms.registry import AlgorithmRegistry


class DummyAlgorithm(Algorithm):
    algorithm_name = "DUMMY"

    def optimize(self, evaluator, rng):
        pass


@pytest.fixture(autouse=True)
def isolate_registry(monkeypatch):
    """Prevent registry changes from affecting other tests."""
    monkeypatch.setattr(
        AlgorithmRegistry,
        "_algorithms",
        AlgorithmRegistry._algorithms.copy(),
    )


def test_pso_is_registered():
    assert AlgorithmRegistry.is_registered("PSO")


def test_names_contains_pso():
    assert "PSO" in AlgorithmRegistry.names()


def test_register_algorithm():
    AlgorithmRegistry.register(DummyAlgorithm)

    assert AlgorithmRegistry.is_registered("DUMMY")
    assert AlgorithmRegistry.get("DUMMY") is DummyAlgorithm


def test_create_algorithm():
    algorithm = AlgorithmRegistry.create(
        "PSO",
        population_size=20,
        inertia_weight=0.5,
    )

    assert isinstance(algorithm, Algorithm)
    assert algorithm.population_size == 20
    assert algorithm.inertia_weight == 0.5


def test_create_is_case_insensitive():
    algorithm = AlgorithmRegistry.create(
        "pso",
        population_size=20,
    )

    assert algorithm.algorithm_name == "PSO"


def test_duplicate_registration_raises_error():
    AlgorithmRegistry.register(DummyAlgorithm)

    with pytest.raises(ValueError, match="already registered"):
        AlgorithmRegistry.register(DummyAlgorithm)


def test_replace_registration():
    class ReplacementAlgorithm(DummyAlgorithm):
        algorithm_name = "DUMMY"

    AlgorithmRegistry.register(DummyAlgorithm)

    AlgorithmRegistry.register(
        ReplacementAlgorithm,
        replace=True,
    )

    assert AlgorithmRegistry.get("DUMMY") is ReplacementAlgorithm


def test_unknown_algorithm_raises_error():
    with pytest.raises(ValueError, match="Unknown algorithm"):
        AlgorithmRegistry.create("UNKNOWN")


def test_register_non_algorithm_raises_error():
    class InvalidAlgorithm:
        algorithm_name = "INVALID"

    with pytest.raises(TypeError, match="inherit from Algorithm"):
        AlgorithmRegistry.register(InvalidAlgorithm)


def test_register_invalid_class_raises_error():
    with pytest.raises(TypeError, match="must be a class"):
        AlgorithmRegistry.register("PSO")


def test_empty_name_raises_error():
    with pytest.raises(ValueError, match="non-empty string"):
        AlgorithmRegistry.get(" ")

def test_de_is_registered():
    from algorithms.de import DE

    assert AlgorithmRegistry.is_registered("DE")
    assert AlgorithmRegistry.get("DE") is DE


def test_create_de():
    algorithm = AlgorithmRegistry.create(
        "DE",
        population_size=40,
        mutation_factor=0.6,
        crossover_rate=0.8,
    )

    from algorithms.de import DE

    assert isinstance(algorithm, DE)
    assert algorithm.population_size == 40
    assert algorithm.mutation_factor == 0.6
    assert algorithm.crossover_rate == 0.8