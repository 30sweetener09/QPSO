"""Dynamic Multi-Swarm PSO.

Nguồn: J. J. Liang, P. N. Suganthan (2005). Dynamic multi-swarm particle swarm optimizer.
IEEE Swarm Intelligence Symposium, pp. 124-129.
- Bầy được chia thành nhiều bầy con rất nhỏ (3 hạt mỗi bầy, 10 bầy con). Mỗi hạt học
  từ pbest của chính nó và lbest (pbest tốt nhất) của bầy con.
- Sau mỗi R = 5 thế hệ, các bầy con được trộn và chia lại ngẫu nhiên.
- 10% ngân sách cuối: cả bầy gộp thành một (dùng gbest) để khai thác.
- w = 0.729, c1 = c2 = 1.49445, Vmax = 0.2·(ub - lb).
Ghi chú: biên bản họp ghi "3-5 bầy con"; bài gốc dùng nhiều bầy con nhỏ (3 hạt), ở đây
theo bài gốc. Quy ước nhóm: pha cuối tính theo FES; cắt vị trí về biên và đặt vận tốc
về 0 ở chiều bị cắt.
"""
import numpy as np

from evobench import Optimizer, register, repair_bounds


@register("dms_pso")
class DMSPSO(Optimizer):
    defaults = {"n_subswarms": 10, "subswarm_size": 3, "regroup_period": 5, "w": 0.729,
                "c1": 1.49445, "c2": 1.49445, "vmax_frac": 0.2, "global_phase": 0.1}

    def run(self, problem, rng):
        p = self.params
        m, s, d = p["n_subswarms"], p["subswarm_size"], problem.dim
        n = m * s
        vmax = p["vmax_frac"] * (problem.ub - problem.lb)
        X = rng.uniform(problem.lb, problem.ub, (n, d))
        V = rng.uniform(-vmax, vmax, (n, d))
        P, fP = X.copy(), problem.evaluate(X)
        groups = rng.permutation(n).reshape(m, s)
        gen = 0
        while not problem.exhausted:
            if problem.progress >= 1.0 - p["global_phase"]:
                guide = np.broadcast_to(P[np.argmin(fP)], (n, d))
            else:
                if gen > 0 and gen % p["regroup_period"] == 0:
                    groups = rng.permutation(n).reshape(m, s)
                best_in_group = groups[np.arange(m), np.argmin(fP[groups], axis=1)]
                owner = np.empty(n, dtype=int)
                owner[groups.ravel()] = np.repeat(best_in_group, s)
                guide = P[owner]
            r1, r2 = rng.random((n, d)), rng.random((n, d))
            V = np.clip(p["w"] * V + p["c1"] * r1 * (P - X) + p["c2"] * r2 * (guide - X),
                        -vmax, vmax)
            moved = X + V
            X = repair_bounds(moved, problem.lb, problem.ub, "clip")
            V[X != moved] = 0.0
            fX = problem.evaluate(X)
            better = fX < fP
            P[better], fP[better] = X[better], fX[better]
            gen += 1
