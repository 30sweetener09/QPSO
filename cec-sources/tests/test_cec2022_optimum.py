import ctypes
from pathlib import Path

import numpy as np


# Chỉnh hai đường dẫn này theo cấu trúc dự án.
CEC_DIR = Path(__file__).parent.parent / "cec2022-cpp" / "C-Code"

LIB_PATH = CEC_DIR / "libcec2022.dylib"
DATA_DIR = CEC_DIR / "input_data"


EXPECTED_BIAS = {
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


# Load native library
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


def evaluate_native(func_id: int, x: np.ndarray) -> float:
    """Evaluate one candidate using the native CEC2022 library."""

    x = np.ascontiguousarray(
        np.asarray(x, dtype=np.float64).reshape(1, -1)
    )

    fitness = np.empty(1, dtype=np.float64)

    status = evaluate(
        x.ctypes.data_as(DoublePtr),
        fitness.ctypes.data_as(DoublePtr),
        x.shape[1],
        1,
        func_id,
    )

    if status != 0:
        raise RuntimeError(
            f"Native evaluation failed: F{func_id}, status={status}"
        )

    if not np.isfinite(fitness[0]):
        raise ValueError(
            f"Non-finite fitness: F{func_id}, value={fitness[0]}"
        )

    return float(fitness[0])


def load_optimum(func_id: int, dimension: int) -> np.ndarray:
    """Read the first shift vector from the CEC2022 data file."""

    path = DATA_DIR / f"shift_data_{func_id}.txt"

    if not path.exists():
        raise FileNotFoundError(path)

    values = np.loadtxt(path, dtype=np.float64).reshape(-1)

    if values.size < dimension:
        raise ValueError(
            f"Not enough shift values in {path}: "
            f"expected at least {dimension}, got {values.size}"
        )

    x_opt = values[:dimension]

    if np.any(np.abs(x_opt) > 100):
        raise ValueError(
            f"Optimum is outside [-100, 100]: F{func_id}, D={dimension}"
        )

    return x_opt


def main():
    all_passed = True

    for dimension in (10, 20):
        print(f"\n========== D = {dimension} ==========")

        for func_id, expected in EXPECTED_BIAS.items():
            x_opt = load_optimum(func_id, dimension)

            actual = evaluate_native(func_id, x_opt)

            error = abs(actual - expected)

            passed = np.isclose(
                actual,
                expected,
                rtol=0.0,
                atol=1e-6,
            )

            all_passed &= passed

            status = "PASS" if passed else "FAIL"

            print(
                f"F{func_id:02d} | "
                f"Expected={expected:.8f} | "
                f"Actual={actual:.8f} | "
                f"Error={error:.3e} | "
                f"{status}"
            )

    print("\nOverall:", "PASS" if all_passed else "FAIL")

    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()