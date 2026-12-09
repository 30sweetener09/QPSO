import ctypes
from pathlib import Path

import numpy as np


LIB_PATH = Path(__file__).parent.parent / "cec2022-cpp" / "C-Code" / "libcec2022.dylib"

lib = ctypes.CDLL(str(LIB_PATH))

DoublePtr = ctypes.POINTER(ctypes.c_double)

evaluate = lib.cec22_evaluate
evaluate.argtypes = [
    DoublePtr,
    DoublePtr,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
]
evaluate.restype = ctypes.c_int


def evaluate_function(func_num: int, dimension: int) -> np.ndarray:
    population_size = 3

    X = np.zeros(
        (population_size, dimension),
        dtype=np.float64,
        order="C",
    )
    F = np.empty(population_size, dtype=np.float64)

    status = evaluate(
        X.ctypes.data_as(DoublePtr),
        F.ctypes.data_as(DoublePtr),
        dimension,
        population_size,
        func_num,
    )

    if status != 0:
        raise RuntimeError(
            f"CEC2022 evaluation failed: "
            f"F{func_num}, D={dimension}, status={status}"
        )

    if not np.isfinite(F).all():
        raise ValueError(
            f"Non-finite fitness: F{func_num}, D={dimension}, "
            f"values={F}"
        )

    return F


if __name__ == "__main__":
    for dimension in (10, 20):
        for func_num in range(1, 13):
            fitness = evaluate_function(func_num, dimension)

            print(
                f"F{func_num:02d} | D={dimension:2d} | "
                f"Fitness={fitness}"
            )

    print("\nAll CEC2022 native evaluates passed.")