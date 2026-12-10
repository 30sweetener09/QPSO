"""L-SHADE: SHADE với giảm kích thước quần thể tuyến tính.

Nguồn: R. Tanabe, A. Fukunaga (2014). Improving the search performance of SHADE using
linear population size reduction. IEEE CEC, pp. 1658-1665.
- Đột biến current-to-pbest/1 có archive, lai ghép nhị phân.
- F ~ Cauchy(M_F, 0.1) (sinh lại nếu <= 0, cắt về 1 nếu > 1); CR ~ N(M_CR, 0.1) cắt về
  [0, 1]; M_CR mang "giá trị kết thúc" thì CR = 0.
- Bộ nhớ H = 6 ô, khởi tạo 0.5; cập nhật bằng trung bình Lehmer có trọng số |Δf| cho
  cả F và CR.
- N_init = round(18·D), N_min = 4, giảm tuyến tính theo FES; archive tối đa
  round(2.6·N); p = 0.11.
- Xử lý biên: tọa độ vi phạm = (cha + biên) / 2.
"""
import numpy as np

from evobench import Optimizer, register, repair_bounds

TERMINAL = -1.0  # "giá trị kết thúc" của M_CR


@register("lshade")
class LSHADE(Optimizer):
    defaults = {"n_init_per_dim": 18, "n_min": 4, "memory_size": 6, "arc_rate": 2.6,
                "p_best": 0.11}

    def run(self, problem, rng):
        p = self.params
        d = problem.dim
        n_init = int(round(p["n_init_per_dim"] * d))
        n_min, H = p["n_min"], p["memory_size"]
        X = rng.uniform(problem.lb, problem.ub, (n_init, d))
        f = problem.evaluate(X)
        archive = np.empty((0, d))
        m_f, m_cr = np.full(H, 0.5), np.full(H, 0.5)
        k = 0

        while not problem.exhausted:
            n = len(X)
            r = rng.integers(0, H, n)
            cr = np.clip(rng.normal(m_cr[r], 0.1), 0.0, 1.0)
            cr[m_cr[r] == TERMINAL] = 0.0
            F = m_f[r] + 0.1 * rng.standard_cauchy(n)
            while np.any(F <= 0):
                bad = F <= 0
                F[bad] = m_f[r[bad]] + 0.1 * rng.standard_cauchy(int(bad.sum()))
            F = np.minimum(F, 1.0)

            n_top = max(int(round(p["p_best"] * n)), 2)
            pbest = X[np.argsort(f)[:n_top][rng.integers(0, n_top, n)]]
            r1 = self._pick(n, n, rng, exclude=[np.arange(n)])
            union = np.vstack([X, archive])
            r2 = self._pick(n, len(union), rng, exclude=[np.arange(n), r1])
            V = X + F[:, None] * (pbest - X) + F[:, None] * (X[r1] - union[r2])
            V = repair_bounds(V, problem.lb, problem.ub, "midpoint", parent=X)
            cross = rng.random((n, d)) < cr[:, None]
            cross[np.arange(n), rng.integers(0, d, n)] = True
            U = np.where(cross, V, X)
            fu = problem.evaluate(U)

            success = fu < f
            if success.any():
                archive = np.vstack([archive, X[success]])
                delta = f[success] - fu[success]
                w = delta / delta.sum()
                s_f, s_cr = F[success], cr[success]
                if m_cr[k] == TERMINAL or s_cr.max() == 0:
                    m_cr[k] = TERMINAL
                else:
                    m_cr[k] = np.sum(w * s_cr ** 2) / np.sum(w * s_cr)
                m_f[k] = np.sum(w * s_f ** 2) / np.sum(w * s_f)
                k = (k + 1) % H
            replace = fu <= f
            X[replace], f[replace] = U[replace], fu[replace]

            # Giảm kích thước quần thể tuyến tính theo FES, bỏ các cá thể kém nhất.
            n_next = int(round((n_min - n_init) / problem.max_fes * problem.fes + n_init))
            n_next = max(n_next, n_min)
            if n_next < len(X):
                keep = np.argsort(f)[:n_next]
                X, f = X[keep], f[keep]
            arc_max = int(round(p["arc_rate"] * len(X)))
            if len(archive) > arc_max:
                archive = archive[rng.choice(len(archive), arc_max, replace=False)]

    @staticmethod
    def _pick(n, size, rng, exclude):
        """Mỗi i một chỉ số trong [0, size), khác mọi chỉ số tương ứng trong `exclude`."""
        idx = rng.integers(0, size, n)
        while True:
            clash = np.zeros(n, dtype=bool)
            for e in exclude:
                clash |= idx == e
            if not clash.any():
                return idx
            idx[clash] = rng.integers(0, size, int(clash.sum()))
