
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExperimentMetadata:
    """Additional information required to reproduce an experiment."""

    schema_version: str = "1.0"

    # Experiment configuration
    base_seed: int = 42
    num_runs: int = 30

    # Configuration of the algorithm and benchmark
    algorithm_config: dict[str, Any] = field(default_factory=dict)
    benchmark_config: dict[str, Any] = field(default_factory=dict)

    # Configuration fingerprint
    config_fingerprint: str = ""

    # Runtime environment
    created_at: str = ""
    python_version: str = ""
    numpy_version: str = ""
    environment_config: dict[str, Any] = field(default_factory=dict)
