"""Differential Evolution, chiến lược DE/rand/1/bin.

Nguồn: R. Storn, K. Price (1997). Differential evolution - a simple and efficient
heuristic for global optimization over continuous spaces. J. Global Optimization 11: 341-359.
Tham số theo biên bản họp: F = 0.5, CR = 0.9 (biên bản: F là 0.5 hoặc 0.8, CR trong
[0.5, 0.9]). ⚠ N = 100 và xử lý biên clip là giá trị nhóm đặt, cần chốt.
"""
import numpy as np

from evobench import Optimizer, register, repair_bounds


def distinct_indices(n, k, rng):
    """Với mỗi i, chọn k chỉ số khác nhau trong [0, n) và khác i. Trả về mảng (n, k)."""
    keys = rng.random((n, n))
    keys[np.arange(n), np.arange(n)] = np.inf
    return np.argsort(keys, axis=1)[:, :k]


@register("de")
class DE(Optimizer):
    defaults = {"pop_size": 100, "F": 0.5, "CR": 0.9}

    def run(self, problem, rng):
        p = self.params
        n, d = p["pop_size"], problem.dim
        X = rng.uniform(problem.lb, problem.ub, (n, d))
        f = problem.evaluate(X)
        while not problem.exhausted:
            r = distinct_indices(n, 3, rng)
            V = X[r[:, 0]] + p["F"] * (X[r[:, 1]] - X[r[:, 2]])
            cross = rng.random((n, d)) < p["CR"]
            cross[np.arange(n), rng.integers(0, d, n)] = True   # j_rand
            U = repair_bounds(np.where(cross, V, X), problem.lb, problem.ub, "clip")
            fu = problem.evaluate(U)
            better = fu <= f
            X[better], f[better] = U[better], fu[better]
