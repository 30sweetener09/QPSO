
import ctypes
from pathlib import Path

import numpy as np

from benchmarks.base import Benchmark


SUPPORTED_FUNCTIONS = set(range(1, 13))
SUPPORTED_DIMENSIONS = {10, 20}

OPTIMUM_VALUES = {
    1: 300.0,
    2: 400.0,
    3: 600.0,
    4: 800.0,
    5: 900.0,
    6: 1800.0,
    7: 2000.0,
    8: 2200.0,
    9: 2300.0,
    10: 2400.0,
    11: 2600.0,
    12: 2700.0,
}


def _load_library() -> ctypes.CDLL:
    """Load the native CEC2022 shared library."""

    project_root = Path(__file__).resolve().parents[2]

    library_path = (
        project_root
        / "cec-sources"
        / "cec2022-cpp"
        / "C-Code"
        / "libcec2022.dylib"
    )

    if not library_path.exists():
        raise FileNotFoundError(
            f"CEC2022 shared library not found: {library_path}"
        )

    library = ctypes.CDLL(str(library_path))

    double_pointer = ctypes.POINTER(ctypes.c_double)

    library.cec22_evaluate.argtypes = [
        double_pointer,
        double_pointer,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]

    library.cec22_evaluate.restype = ctypes.c_int

    return library


# Load the library once and reuse it.
_CEC2022_LIBRARY = _load_library()


class CEC2022Benchmark(Benchmark):
    """CEC2022 benchmark adapter using native C++ implementation."""

    def __init__(
        self,
        function_id: int,
        dimension: int,
    ) -> None:
        if function_id not in SUPPORTED_FUNCTIONS:
            raise ValueError(
                f"Unsupported CEC2022 function: F{function_id}"
            )

        if dimension not in SUPPORTED_DIMENSIONS:
            raise ValueError(
                f"Unsupported CEC2022 dimension: {dimension}"
            )

        super().__init__(
            function_id=function_id,
            dimension=dimension,
            lower_bound=-100.0,
            upper_bound=100.0,
            optimum=OPTIMUM_VALUES[function_id],
        )

    def _evaluate_batch(
        self,
        population: np.ndarray,
    ) -> np.ndarray:
        population_size = population.shape[0]

        fitness = np.empty(
            population_size,
            dtype=np.float64,
        )

        double_pointer = ctypes.POINTER(ctypes.c_double)

        status = _CEC2022_LIBRARY.cec22_evaluate(
            population.ctypes.data_as(double_pointer),
            fitness.ctypes.data_as(double_pointer),
            self.dimension,
            population_size,
            self.function_id,
        )

        if status != 0:
            raise RuntimeError(
                f"CEC2022 evaluation failed: "
                f"F{self.function_id}, D={self.dimension}, "
                f"status={status}"
            )

        return fitness
