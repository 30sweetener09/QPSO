
from abc import ABC, abstractmethod

import numpy as np


class Algorithm(ABC):
    """
    Base interface for continuous optimization algorithms.
    """

    algorithm_name: str = "Unnamed"

    def __init__(self, **config):
        self.config = config

    @abstractmethod
    def optimize(self, evaluator, rng: np.random.Generator) -> None:
        """
        Run the optimization process.

        Parameters
        ----------
        evaluator:
            Object responsible for objective evaluation and FES tracking.

        rng:
            Random number generator for this independent run.
        """
        raise NotImplementedError
