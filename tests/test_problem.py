import numpy as np
import pytest

from evobench import BudgetExhausted, OutOfBoundsError, Problem, repair_bounds
from evobench import conventions as C


class SequenceFunction:
    """Hàm giả: lần đánh giá thứ k trả về values[k] (+ f_opt), bất kể x."""

    def __init__(self, values, dim=3, f_opt=100.0):
        self.values = list(values)
        self.dim, self.lb, self.ub, self.f_opt = dim, -100.0, 100.0, f_opt
        self.calls = 0

    def __call__(self, X):
        out = np.array(self.values[self.calls:self.calls + len(X)]) + self.f_opt
        self.calls += len(X)
        return out


def test_budget_is_counted_and_truncated():
    p = Problem(SequenceFunction(np.arange(20, 0, -1.0)), max_fes=10, stop_at_target=False)
    f1 = p.evaluate(np.zeros((7, 3)))
    assert p.fes == 7 and np.all(np.isfinite(f1))
    f2 = p.evaluate(np.zeros((7, 3)))
    assert p.fes == 10 and p.exhausted
    assert np.all(np.isfinite(f2[:3])) and np.all(np.isinf(f2[3:]))
    with pytest.raises(BudgetExhausted):
        p.evaluate(np.zeros(3))


def test_single_point_returns_float():
    p = Problem(SequenceFunction([5.0]), max_fes=1, stop_at_target=False)
    assert p.evaluate(np.zeros(3)) == 105.0


def test_out_of_bounds_and_nan_are_rejected():
    p = Problem(SequenceFunction([1.0] * 5), max_fes=5)
    with pytest.raises(OutOfBoundsError):
        p.evaluate(np.array([0.0, 100.5, 0.0]))
    with pytest.raises(ValueError):
        p.evaluate(np.array([0.0, np.nan, 0.0]))
    assert p.fes == 0


def test_bounds_are_read_only():
    p = Problem(SequenceFunction([1.0]), max_fes=1)
    with pytest.raises(ValueError):
        p.lb[0] = 0.0


def test_curve_matches_running_minimum():
    rng = np.random.default_rng(0)
    errors = rng.uniform(1, 1000, 1000)
    p = Problem(SequenceFunction(errors), max_fes=1000, stop_at_target=False)
    for size in rng.integers(1, 40, 200):
        if p.exhausted:
            break
        p.evaluate(np.zeros((int(size), 3)))
    if not p.exhausted:
        p.evaluate(np.zeros((p.remaining, 3)))
    fes, curve = p.curve()
    expected = np.minimum.accumulate(errors)[fes - 1]
    np.testing.assert_allclose(curve, expected)
    assert p.best_error == pytest.approx(errors.min())


def test_stop_at_target():
    errors = [10.0, 5.0, 1e-9, 3.0, 7.0, 8.0]
    p = Problem(SequenceFunction(errors + [1.0] * 100), max_fes=100, stop_at_target=True)
    p.evaluate(np.zeros((4, 3)))
    assert p.exhausted and p.fes == 4 and p.fes_to_target == 3
    _, curve = p.curve()
    assert curve[-1] == pytest.approx(1e-9)
    assert C.clean_error(p.best_error) == 0.0


def test_repair_bounds_methods():
    lb, ub = -np.ones(3), np.ones(3)
    X = np.array([[-3.0, 0.5, 1.5]])
    np.testing.assert_allclose(repair_bounds(X, lb, ub, "clip"), [[-1.0, 0.5, 1.0]])
    np.testing.assert_allclose(repair_bounds(X, lb, ub, "reflect"), [[1.0, 0.5, 0.5]])
    np.testing.assert_allclose(repair_bounds(X, lb, ub, "midpoint", parent=np.zeros(3)),
                               [[-0.5, 0.5, 0.5]])
    R = repair_bounds(X, lb, ub, "random", rng=np.random.default_rng(1))
    assert R[0, 1] == 0.5 and np.all((R >= lb) & (R <= ub))


def test_seeds_are_independent_of_algorithm_and_distinct_across_runs():
    seeds = {C.run_seed("cec2017", 1, 10, r) for r in range(C.N_RUNS)}
    assert len(seeds) == C.N_RUNS
    assert C.run_seed("cec2017", 1, 10, 0) == C.run_seed("cec2017", 1, 10, 0)


def test_protocol_budgets():
    assert C.max_fes("cec2017", 30) == 300_000
    assert C.max_fes("cec2022", 10) == 200_000
    assert C.max_fes("cec2022", 20) == 1_000_000
    assert 2 not in C.SUITES["cec2017"].funcs and len(C.SUITES["cec2017"].funcs) == 29
    assert len(C.SUITES["cec2022"].funcs) == 12
