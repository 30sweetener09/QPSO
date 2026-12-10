"""Comprehensive Learning PSO.

Nguồn: J. J. Liang, A. K. Qin, P. N. Suganthan, S. Baskar (2006). Comprehensive learning
particle swarm optimizer for global optimization of multimodal functions. IEEE TEC
10(3): 281-295.
- Mỗi chiều d của hạt i học từ pbest của một hạt khác (chọn bằng tournament 2 hạt) với
  xác suất Pc_i = 0.05 + 0.45·(exp(10(i-1)/(ps-1)) - 1)/(exp(10) - 1), ngược lại học từ
  pbest của chính nó; nếu mọi chiều đều tự học thì chọn ngẫu nhiên 1 chiều để học hạt khác.
- Chọn lại exemplar khi pbest của hạt không cải thiện sau m = 7 thế hệ.
- w giảm tuyến tính 0.9 -> 0.4, c = 1.49445, Vmax = 0.2·(ub - lb).
- Hạt nằm ngoài miền không được đánh giá (và không cập nhật pbest) cho đến khi quay lại.
- Kích thước bầy: bài gốc dùng 10 cho D = 10 và 40 cho D = 30; ở đây pop_size = None
  nghĩa là 10 nếu D <= 10, ngược lại 40.
Quy ước nhóm: w theo FES (problem.progress).
"""
import numpy as np

from evobench import Optimizer, register


@register("clpso")
class CLPSO(Optimizer):
    defaults = {"pop_size": None, "w_start": 0.9, "w_end": 0.4, "c": 1.49445,
                "refresh_gap": 7, "vmax_frac": 0.2}

    def run(self, problem, rng):
        p = self.params
        d = problem.dim
        n = p["pop_size"] or (10 if d <= 10 else 40)
        i = np.arange(n)
        self.pc = 0.05 + 0.45 * (np.exp(10 * i / (n - 1)) - 1) / (np.exp(10) - 1)
        vmax = p["vmax_frac"] * (problem.ub - problem.lb)

        X = rng.uniform(problem.lb, problem.ub, (n, d))
        V = rng.uniform(-vmax, vmax, (n, d))
        P, fP = X.copy(), problem.evaluate(X)
        flag = np.zeros(n, dtype=int)
        exemplar = np.vstack([self._exemplar(k, fP, d, rng) for k in range(n)])

        while not problem.exhausted:
            for k in np.flatnonzero(flag >= p["refresh_gap"]):
                exemplar[k] = self._exemplar(k, fP, d, rng)
                flag[k] = 0
            w = p["w_start"] - (p["w_start"] - p["w_end"]) * problem.progress
            E = P[exemplar, np.arange(d)]
            V = np.clip(w * V + p["c"] * rng.random((n, d)) * (E - X), -vmax, vmax)
            X = X + V
            inside = np.all((X >= problem.lb) & (X <= problem.ub), axis=1)
            if not inside.any():
                continue
            idx = np.flatnonzero(inside)
            fX = problem.evaluate(X[idx])
            better = fX < fP[idx]
            P[idx[better]], fP[idx[better]] = X[idx[better]], fX[better]
            flag[idx[better]] = 0
            flag[idx[~better]] += 1

    def _exemplar(self, k, fP, d, rng):
        n = len(fP)
        others = np.delete(np.arange(n), k)
        learn = rng.random(d) < self.pc[k]
        ex = np.full(d, k)
        if learn.any():
            pairs = rng.choice(others, (int(learn.sum()), 2))
            winners = np.where(fP[pairs[:, 0]] <= fP[pairs[:, 1]], pairs[:, 0], pairs[:, 1])
            ex[learn] = winners
        if np.all(ex == k):
            ex[rng.integers(d)] = rng.choice(others)
        return ex
