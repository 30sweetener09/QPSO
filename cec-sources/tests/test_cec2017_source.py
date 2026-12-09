
import time

import numpy as np

from cec2017.functions import all_functions


# ==========================================
# Configuration
# ==========================================

DIMENSIONS = [10, 30, 50, 100]

LOWER_BOUND = -100.0
UPPER_BOUND = 100.0

# Number of solutions evaluated for each test.
# This is only a smoke test, not an optimization experiment.
N_SAMPLES = 3

RANDOM_SEED = 42

# F2 is deprecated in the CEC2017 benchmark protocol.
EXCLUDED_FUNCTIONS = {"f2"}


# ==========================================
# Prepare functions
# ==========================================

functions = [
    f for f in all_functions
    if f.__name__ not in EXCLUDED_FUNCTIONS
]

print("=" * 70)
print("CEC2017 BENCHMARK TEST")
print("=" * 70)

print(f"Number of functions : {len(functions)}")
print(f"Dimensions          : {DIMENSIONS}")
print(f"Samples per test    : {N_SAMPLES}")
print(f"Total test cases    : {len(functions) * len(DIMENSIONS)}")

rng = np.random.default_rng(RANDOM_SEED)


# ==========================================
# Run all functions and dimensions
# ==========================================

total_tests = 0
passed_tests = 0
failed_tests = 0

errors = []

start_time = time.perf_counter()

for dimension in DIMENSIONS:

    print(f"\n{'=' * 70}")
    print(f"DIMENSION: {dimension}")
    print("=" * 70)

    # Generate random population
    X = rng.uniform(
        LOWER_BOUND,
        UPPER_BOUND,
        size=(N_SAMPLES, dimension),
    )

    for func in functions:

        total_tests += 1

        try:
            # Evaluate population
            values = np.asarray(
                func(X),
                dtype=np.float64,
            )

            # Validate output shape
            assert values.shape == (N_SAMPLES,), (
                f"Expected shape {(N_SAMPLES,)}, "
                f"got {values.shape}"
            )

            # Validate numerical values
            assert np.all(np.isfinite(values)), (
                "Output contains NaN or Inf"
            )

            passed_tests += 1

            print(
                f"[PASS] {func.__name__:>4} "
                f"| D={dimension:<3} "
                f"| Best={np.min(values):.6e}"
            )

        except Exception as exc:

            failed_tests += 1

            errors.append({
                "function": func.__name__,
                "dimension": dimension,
                "error": str(exc),
            })

            print(
                f"[FAIL] {func.__name__:>4} "
                f"| D={dimension:<3} "
                f"| Error: {exc}"
            )


# ==========================================
# Summary
# ==========================================

elapsed_time = time.perf_counter() - start_time

print("\n")
print("=" * 70)
print("CEC2017 TEST SUMMARY")
print("=" * 70)

print(f"Total tests : {total_tests}")
print(f"Passed      : {passed_tests}")
print(f"Failed      : {failed_tests}")
print(f"Elapsed     : {elapsed_time:.4f} seconds")

if errors:
    print("\nFAILED TESTS:")

    for item in errors:
        print(
            f"- {item['function']} "
            f"| D={item['dimension']} "
            f"| {item['error']}"
        )

if failed_tests == 0:
    print("\nALL CEC2017 TESTS PASSED!")
else:
    print("\nSOME CEC2017 TESTS FAILED!")
    raise SystemExit(1)
