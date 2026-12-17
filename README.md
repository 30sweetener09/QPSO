# QPSO: Continuous Optimization Benchmark Framework

A Python framework for implementing, evaluating, and comparing
population-based algorithms on continuous optimization problems. The
project focuses on researching and improving **Quantum-behaved Particle
Swarm Optimization (QPSO)**.

## 1. Project Overview

The framework uses a shared black-box evaluation pipeline: - Algorithms
generate and update candidate solutions. - Benchmark adapters provide
objective-function evaluations. - The evaluation layer manages FES
budgets, independent runs, random seeds, statistics, convergence
tracking, and result collection. - All algorithms use a common interface
so new methods can be added without changing the evaluation pipeline.

### Algorithms

  Algorithm       Status
  --------------- -------------
  PSO             Implemented
  DE              Implemented
  QPSO            Implemented
  GA              Planned
  QPSO variants   Planned

### Benchmark Suites

  Benchmark                 Functions Dimensions        Bounds
  ----------- ----------------------- ----------------- ---------------
  CEC2017       F1--F30, excluding F2 10, 30, 50, 100   \[-100, 100\]
  CEC2022                     F1--F12 10, 20            \[-100, 100\]

  Setting                 CEC2017                            CEC2022
  ------------------ ------------ ----------------------------------
  Independent runs             30                                 30
  Maximum FES          10,000 × D   200,000 (D=10); 1,000,000 (D=20)
  Error                f(x) - f\*                         f(x) - f\*
  Error threshold            1e-8                               1e-8

Errors below `1e-8` are treated as zero for statistical reporting. FES
means the maximum number of objective-function evaluations, not the
number of iterations.

## 2. Architecture

``` text
QPSO/
├── algorithms/       # Algorithm implementations and common interface
├── benchmarks/       # Benchmark adapters
├── cec-sources/      # CEC2017 and CEC2022 source code
├── evaluation/
│   ├── analysis/     # Statistics, convergence, comparison, timing
│   ├── config/       # Experiment configuration
│   ├── execution/    # Individual experiments and benchmark suites
│   ├── reporting/    # Result export and inspection
│   ├── results/      # Result structures and metadata
│   └── tracking/     # FES budget and checkpoints
├── scripts/          # Command-line entry points
├── tests/            # Algorithm, benchmark, and evaluation tests
├── experiments/      # Results, analysis, and logs
├── requirements.txt
└── README.md
```

The directory tree represents the intended organization; some files may
not exist in every development branch.

## 3. Installation

### Requirements

-   Python 3.12 or newer, subject to dependency compatibility
-   NumPy and pytest
-   CEC2017 Python package
-   Compiled CEC2022 native library
-   C++ compiler when building CEC2022

The project has been developed and tested on macOS. Native-library build
steps may differ on Linux and Windows.

### Setup

``` bash
git clone <repository-url>
cd QPSO

python3 -m venv .qpso_venv
source .qpso_venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

If CEC2017 is not included in the requirements:

``` bash
pip install git+https://github.com/tilleyd/cec2017-py
```

### CEC2022 Native Library

CEC2022 is accessed through a C++ shared library using Python `ctypes`.
The current macOS setup expects:

``` text
cec-sources/cec2022-cpp/C-Code/libcec2022.dylib
```

Build the library from the corresponding CEC2022 source before running
CEC2022 experiments. If its location differs, update the path in
`benchmarks/cec2022/loader.py`. Use the platform-appropriate extension
(`.dylib`, `.so`, or `.dll`).

### Verify Installation

``` bash
pytest
```

## 4. Evaluation Framework

Every algorithm inherits from `Algorithm` in `algorithms/base.py` and
implements:

``` python
def optimize(self, evaluator, rng):
    ...
```

-   `evaluator` evaluates candidate solutions and tracks the FES budget.
-   `rng` is a NumPy random generator used for reproducible random
    operations.

Algorithms must call `evaluator.evaluate()` rather than calling
benchmark functions directly or maintaining their own FES counter. The
evaluator tracks evaluations, enforces the budget, records the best
solution, and collects convergence information.

Each experiment consists of independent runs. Every run receives a
deterministic seed, uses a fresh algorithm instance, and records its
best solution, fitness, error, evaluation count, and runtime.
Checkpoints can be saved after completed runs.

After all runs, the framework reports: - Best and worst error - Mean and
standard deviation - Median, first quartile (Q1), and third quartile
(Q3) - Success rate - Convergence information aligned with function
evaluations

## 5. Running Experiments

The current CLI supports **PSO**. Function IDs and dimensions must be
specified explicitly.

### Small smoke test

``` bash
python -m scripts.run_experiment \
    --algorithm PSO \
    --benchmark cec2022 \
    --functions 1 \
    --dimensions 10 \
    --runs 3 \
    --max-fes 1000
```

This is a smoke test, not an official benchmark experiment.

### Full CEC2017 suite

``` bash
python -m scripts.run_experiment --algorithm PSO --benchmark cec2017

```

### Full CEC2022 suite

``` bash
python -m scripts.run_experiment --algorithm PSO --benchmark cec2022
```

### Main CLI options

  Argument                    Description
  --------------------------- ------------------------------------
  `--algorithm`               Algorithm to run (currently PSO)
  `--benchmark`               `cec2017` or `cec2022`
  `--functions`               Function IDs
  `--dimensions`              Problem dimensions
  `--runs`                    Number of independent runs
  `--seed`                    Base random seed
  `--max-fes`                 Override the configured FES budget
  `--output-dir`              Result output directory
  `--population-size`         PSO population size
  `--inertia-weight`          PSO inertia weight
  `--cognitive-coefficient`   PSO cognitive coefficient
  `--social-coefficient`      PSO social coefficient

Benchmark defaults are defined in
`evaluation/config/experiment_config.py`.

The full workload for one algorithm is 3,480 independent runs on CEC2017
(116 problems × 30 runs) and 720 on CEC2022 (24 problems × 30 runs). Run
a smoke test before launching a full suite.

## 6. Experiment Outputs

Results are organized by benchmark, algorithm, function, and dimension.
Example:

``` text
experiments/results/
└── cec2022/
    └── pso/
        └── F1_D10/
            ├── experiment.json
            ├── runs.csv
            ├── statistics.csv
            └── convergence.csv
```

  -----------------------------------------------------------------------
  File                                Contents
  ----------------------------------- -----------------------------------
  `runs.csv`                          Individual run results, seeds, best
                                      solutions, errors, FES, runtime,
                                      and convergence history

  `statistics.csv`                    Aggregated statistics across
                                      independent runs

  `convergence.csv`                   Convergence data aligned by
                                      function evaluations

  `experiment.json`                   Algorithm configuration,
                                      benchmark/problem details, FES,
                                      runs, seed, fingerprint, and
                                      environment metadata
  -----------------------------------------------------------------------

## 7. Adding a New Algorithm

1.  Create a module under `algorithms/`, for example `algorithms/ga.py`.
2.  Inherit from `Algorithm` and implement `optimize(evaluator, rng)`.
3.  Use the supplied `rng` for random operations.
4.  Evaluate solutions only through `evaluator`.
5.  Respect the search bounds and FES budget.
6.  Register the algorithm using `algorithms/registry.py`.
7.  Add unit tests under `tests/algorithms/`.
8.  Integrate it into the CLI when multi-algorithm CLI support is added.

Tests should cover initialization, parameter validation, optimization on
a small synthetic problem, FES compliance, finite results,
reproducibility, and unintended shared state.

## 8. Testing

``` bash
python -m pytest tests/algorithms/ -v
python -m pytest tests/benchmarks/ -v
python -m pytest tests/evaluation/ -v
python -m pytest
```

Before a full experiment, run a small smoke test and verify that the
benchmark loads, the algorithm executes, the FES budget is respected,
output files are generated, statistics are valid, and convergence data
is available.

## 9. Experimental Fairness and Reproducibility

For meaningful comparisons, keep the following conditions consistent: -
Benchmark function and problem dimension - Search bounds and FES
budget - Number of independent runs - Error calculation and success
threshold - Recorded seeds and environment metadata

Algorithm-specific parameters may differ, but must be documented. Do not
compare results produced under different evaluation budgets as if they
were equivalent.

Evaluate and report three distinct aspects: - **Algorithm performance:**
quality of solutions found - **Convergence performance:** speed of
improvement - **Computational performance:** runtime and computational
cost

## 10. Contribution Guidelines

Before contributing, read the base algorithm interface, evaluator
implementation, an existing algorithm and its tests. Implement new
algorithms independently, add tests, run the test suite, perform a smoke
experiment, and document parameters and algorithm sources.

-   Keep algorithm implementations independent.
-   Avoid modifying benchmark source code and algorithm-specific logic
    in the evaluation layer.
-   Use deterministic random generators.
-   Test important edge cases.
-   Record sources of formulas and modifications.
-   Do not overwrite existing experiment results unintentionally.

## 11. References

-   CEC2017 Python implementation:
    [tilleyd/cec2017-py](https://github.com/tilleyd/cec2017-py)
-   CEC2022 benchmark source:
    [P-N-Suganthan/2022-SO-BO](https://github.com/P-N-Suganthan/2022-SO-BO)

Refer to the original benchmark papers and technical reports for formal
descriptions of benchmark functions, protocols, and optimum values.
