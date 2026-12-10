"""Grey Wolf Optimizer.

Nguồn: S. Mirjalili, S. M. Mirjalili, A. Lewis (2014). Grey Wolf Optimizer. Advances in
Engineering Software 69: 46-61. Hệ số a giảm tuyến tính 2 -> 0 (Eq. 3.3); vị trí mới là
trung bình của ba bước hướng về alpha, beta, delta (Eq. 3.5-3.7).

Quy ước nhóm: a theo FES (problem.progress); alpha, beta, delta là ba nghiệm tốt nhất
tìm được đến nay (như code gốc của tác giả, lưu qua các vòng); cắt về biên.
⚠ N = 30 là giá trị thường dùng trong bài gốc, cần chốt.
"""
import numpy as np

from evobench import Optimizer, register, repair_bounds


@register("gwo")
class GWO(Optimizer):
    defaults = {"pop_size": 30}

    def run(self, problem, rng):
        n, d = self.params["pop_size"], problem.dim
        X = rng.uniform(problem.lb, problem.ub, (n, d))
        f = problem.evaluate(X)
        leaders, lf = self._top3(X, f, np.empty((0, d)), np.empty(0))
        while not problem.exhausted:
            a = 2.0 * (1.0 - problem.progress)
            steps = []
            for leader in leaders:
                A = 2 * a * rng.random((n, d)) - a
                Cc = 2 * rng.random((n, d))
                steps.append(leader - A * np.abs(Cc * leader - X))
            X = repair_bounds(np.mean(steps, axis=0), problem.lb, problem.ub, "clip")
            f = problem.evaluate(X)
            leaders, lf = self._top3(X, f, leaders, lf)

    @staticmethod
    def _top3(X, f, leaders, lf):
        allX = np.vstack([leaders, X])
        allf = np.concatenate([lf, f])
        order = np.argsort(allf, kind="stable")[:3]
        return allX[order].copy(), allf[order].copy()
