"""IPOP-CMA-ES (CMA-ES khởi động lại với kích thước quần thể tăng dần), dùng thư viện cma.

Nguồn: N. Hansen, A. Ostermeier (2001). Completely derandomized self-adaptation in
evolution strategies. Evolutionary Computation 9(2): 159-195. Chiến lược khởi động lại:
A. Auger, N. Hansen (2005). A restart CMA evolution strategy with increasing population
size. IEEE CEC, pp. 1769-1776 (nhân đôi kích thước quần thể sau mỗi lần khởi động lại).
- Mọi tham số nội bộ theo mặc định của thư viện cma; lần chạy đầu dùng
  lambda = 4 + floor(3 ln D).
- Biên: tùy chọn bounds của cma (BoundTransform), nên mọi điểm đánh giá đều nằm trong miền.
- Điểm bắt đầu mỗi lần khởi động lại: ngẫu nhiên đều trong miền.
⚠ sigma0 = 50 nằm trong khoảng 30-50 của biên bản họp, cần chốt.
"""
import numpy as np

from evobench import Optimizer, register


@register("cmaes")
class CMAES(Optimizer):
    defaults = {"sigma0": 50.0, "popsize_factor": 2}

    def run(self, problem, rng):
        import cma

        popsize = 4 + int(3 * np.log(problem.dim))
        bounds = [problem.lb.tolist(), problem.ub.tolist()]
        while not problem.exhausted:
            es = cma.CMAEvolutionStrategy(
                rng.uniform(problem.lb, problem.ub), self.params["sigma0"],
                {"bounds": bounds, "popsize": popsize, "seed": int(rng.integers(1, 2**31)),
                 "verbose": -9})
            while not es.stop() and not problem.exhausted:
                X = np.array(es.ask())
                f = problem.evaluate(X)
                if problem.exhausted:
                    break
                es.tell(list(X), f.tolist())
            popsize *= self.params["popsize_factor"]
