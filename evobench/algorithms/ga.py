"""GA mã hóa số thực: chọn lọc tournament, lai ghép SBX, đột biến đa thức, giữ 1 cá thể ưu tú.

Nguồn toán tử:
- SBX: K. Deb, R. B. Agrawal (1995). Simulated binary crossover for continuous search
  space. Complex Systems 9: 115-148.
- Đột biến đa thức: K. Deb, M. Goyal (1996). A combined genetic adaptive search
  (GeneAS) for engineering design. Computer Science and Informatics 26: 30-45.
Tham số theo biên bản họp: pc trong [0.8, 0.95] (chọn 0.9), pm = 1/D, tournament.
Chỉ số phân bố eta_c = eta_m = 20 là giá trị thường dùng của Deb. ⚠ N = 100 là giá
trị nhóm đặt, cần chốt.
"""
import numpy as np

from evobench import Optimizer, register, repair_bounds


@register("ga")
class GA(Optimizer):
    defaults = {"pop_size": 100, "pc": 0.9, "pm": None, "eta_c": 20.0, "eta_m": 20.0,
                "tournament_size": 2}

    def run(self, problem, rng):
        p = self.params
        n, d = p["pop_size"], problem.dim
        n += n % 2  # số chẵn để ghép cặp
        pm = p["pm"] if p["pm"] is not None else 1.0 / d
        lb, ub = problem.lb, problem.ub
        X = rng.uniform(lb, ub, (n, d))
        f = problem.evaluate(X)
        while not problem.exhausted:
            parents = X[self._tournament(f, n, rng)]
            children = self._sbx(parents, p["pc"], p["eta_c"], rng)
            children = self._mutate(children, pm, p["eta_m"], lb, ub, rng)
            children = repair_bounds(children, lb, ub, "clip")
            fc = problem.evaluate(children)
            best = int(np.argmin(f))
            worst_child = int(np.argmax(fc))
            if f[best] < fc[worst_child]:          # giữ cá thể tốt nhất của thế hệ trước
                children[worst_child], fc[worst_child] = X[best], f[best]
            X, f = children, fc

    def _tournament(self, f, n, rng):
        k = self.params["tournament_size"]
        contestants = rng.integers(0, len(f), (n, k))
        return contestants[np.arange(n), np.argmin(f[contestants], axis=1)]

    @staticmethod
    def _sbx(parents, pc, eta, rng):
        p1, p2 = parents[0::2], parents[1::2]
        u = rng.random(p1.shape)
        beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)),
                        (1 / (2 * (1 - u) + 1e-300)) ** (1 / (eta + 1)))
        c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
        c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
        # Mỗi cặp lai với xác suất pc; trong cặp được lai, mỗi biến lai với xác suất 0.5.
        do = (rng.random((len(p1), 1)) < pc) & (rng.random(p1.shape) < 0.5)
        c1, c2 = np.where(do, c1, p1), np.where(do, c2, p2)
        out = np.empty_like(parents)
        out[0::2], out[1::2] = c1, c2
        return out

    @staticmethod
    def _mutate(X, pm, eta, lb, ub, rng):
        u = rng.random(X.shape)
        delta = np.where(u < 0.5, (2 * u) ** (1 / (eta + 1)) - 1,
                         1 - (2 * (1 - u)) ** (1 / (eta + 1)))
        mask = rng.random(X.shape) < pm
        return np.where(mask, X + delta * (ub - lb), X)
