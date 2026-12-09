
import numpy as np
import cec2017.functions as cec_functions

from benchmarks.base import Benchmark


SUPPORTED_FUNCTIONS = set(range(1, 31)) - {2}

SUPPORTED_DIMENSIONS = {10, 30, 50, 100}


class CEC2017Benchmark(Benchmark):
    """CEC2017 benchmark adapter."""

    def __init__(
        self,
        function_id: int,
        dimension: int,
    ) -> None:
        if function_id not in SUPPORTED_FUNCTIONS:
            raise ValueError(
                f"Unsupported CEC2017 function: F{function_id}"
            )

        if dimension not in SUPPORTED_DIMENSIONS:
            raise ValueError(
                f"Unsupported CEC2017 dimension: {dimension}"
            )

        self._function = getattr(
            cec_functions,
            f"f{function_id}",
        )

        super().__init__(
            function_id=function_id,
            dimension=dimension,
            lower_bound=-100.0,
            upper_bound=100.0,
            optimum=100.0 * function_id,
        )

    def _evaluate_batch(
        self,
        population: np.ndarray,
    ) -> np.ndarray:
        return np.asarray(
            self._function(population),
            dtype=np.float64,
        )
