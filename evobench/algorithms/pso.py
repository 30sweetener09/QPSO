"""PSO với hệ số quán tính giảm tuyến tính.

Nguồn: Y. Shi, R. C. Eberhart (1998). A modified particle swarm optimizer. IEEE ICEC;
tham số theo Y. Shi, R. C. Eberhart (1999). Empirical study of particle swarm
optimization. IEEE CEC: w giảm tuyến tính 0.9 -> 0.4, c1 = c2 = 2.0, Vmax = Xmax.
Với miền đối xứng [-100, 100], Vmax = Xmax = 100 = 0.5·(ub - lb).

Quy ước nhóm: w theo FES (problem.progress); vị trí vượt biên được cắt về biên và
vận tốc ở chiều đó đặt về 0; cập nhật gbest đồng bộ (cả bầy một lô).
"""
import numpy as np

from evobench import Optimizer, register, repair_bounds
from evobench.conventions import PSO_FAMILY_POP_SIZE


@register("pso")
class PSO(Optimizer):
    defaults = {"pop_size": PSO_FAMILY_POP_SIZE, "w_start": 0.9, "w_end": 0.4,
                "c1": 2.0, "c2": 2.0, "vmax_frac": 0.5}

    def run(self, problem, rng):
        p = self.params
        n, d = p["pop_size"], problem.dim
        vmax = p["vmax_frac"] * (problem.ub - problem.lb)
        X = rng.uniform(problem.lb, problem.ub, (n, d))
        V = rng.uniform(-vmax, vmax, (n, d))
        P, fP = X.copy(), problem.evaluate(X)
        while not problem.exhausted:
            w = p["w_start"] - (p["w_start"] - p["w_end"]) * problem.progress
            g = P[np.argmin(fP)]
            r1, r2 = rng.random((n, d)), rng.random((n, d))
            V = np.clip(w * V + p["c1"] * r1 * (P - X) + p["c2"] * r2 * (g - X), -vmax, vmax)
            moved = X + V
            X = repair_bounds(moved, problem.lb, problem.ub, "clip")
            V[X != moved] = 0.0
            fX = problem.evaluate(X)
            better = fX < fP
            P[better], fP[better] = X[better], fX[better]
