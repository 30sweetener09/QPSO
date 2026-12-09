import pytest

from evaluation.results.fingerprint import build_fingerprint


def test_same_config_has_same_fingerprint():
    config_a = {
        "algorithm": "PSO",
        "population_size": 30,
        "seed": 42,
    }

    config_b = {
        "seed": 42,
        "population_size": 30,
        "algorithm": "PSO",
    }

    assert build_fingerprint(config_a) == build_fingerprint(config_b)


def test_changed_config_has_different_fingerprint():
    config_a = {"algorithm": "PSO", "population_size": 30}
    config_b = {"algorithm": "PSO", "population_size": 50}

    assert build_fingerprint(config_a) != build_fingerprint(config_b)


def test_changed_seed_has_different_fingerprint():
    config_a = {"algorithm": "PSO", "seed": 42}
    config_b = {"algorithm": "PSO", "seed": 43}

    assert build_fingerprint(config_a) != build_fingerprint(config_b)

def test_same_config_has_same_fingerprint():
    config_a = {
        "algorithm_name": "PSO",
        "algorithm_config": {
            "population_size": 30,
            "inertia_weight": 0.7,
        },
        "base_seed": 42,
    }

    config_b = {
        "base_seed": 42,
        "algorithm_config": {
            "inertia_weight": 0.7,
            "population_size": 30,
        },
        "algorithm_name": "PSO",
    }

    assert build_fingerprint(config_a) == build_fingerprint(config_b)


@pytest.mark.parametrize(
    ("original", "modified"),
    [
        (
            {"algorithm_name": "PSO", "base_seed": 42},
            {"algorithm_name": "DE", "base_seed": 42},
        ),
        (
            {"algorithm_name": "PSO", "base_seed": 42},
            {"algorithm_name": "PSO", "base_seed": 43},
        ),
        (
            {"algorithm_name": "PSO", "max_fes": 1000},
            {"algorithm_name": "PSO", "max_fes": 2000},
        ),
        (
            {"benchmark": "CEC2017", "dimension": 10},
            {"benchmark": "CEC2017", "dimension": 30},
        ),
    ],
)
def test_changed_experiment_config_changes_fingerprint(
    original,
    modified,
):
    assert build_fingerprint(original) != build_fingerprint(modified)


def test_fingerprint_is_sha256_hex():
    fingerprint = build_fingerprint({"algorithm_name": "PSO"})

    assert len(fingerprint) == 64
    assert all(
        character in "0123456789abcdef"
        for character in fingerprint
    )
    