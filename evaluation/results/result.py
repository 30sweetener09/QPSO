
from dataclasses import dataclass, field

import numpy as np


@dataclass
class RunResult:
    """
    Result of one independent optimization run.
    """

    # Experiment identification
    algorithm_name: str
    benchmark_name: str
    function_id: int
    dimension: int
    run_id: int
    random_seed: int

    # Best solution found during this run
    best_solution: np.ndarray
    best_fitness: float
    best_error: float

    # Evaluation information
    n_evaluations: int
    runtime_seconds: float

    # Convergence history
    history_fes: np.ndarray = field(
        default_factory=lambda: np.array(
            [],
            dtype=np.int64,
        )
    )

    history_best_error: np.ndarray = field(
        default_factory=lambda: np.array(
            [],
            dtype=np.float64,
        )
    )

    # Additional information
    metadata: dict = field(default_factory=dict)
