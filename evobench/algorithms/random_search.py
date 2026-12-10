"""Tìm kiếm ngẫu nhiên: thuật toán mẫu nhỏ nhất, dùng để kiểm tra khung.

Không dùng trong báo cáo. Sao chép cấu trúc file này khi viết thuật toán mới.
"""
from evobench import Optimizer, register


@register("random_search")
class RandomSearch(Optimizer):
    defaults = {"pop_size": 50}

    def run(self, problem, rng):
        n = self.params["pop_size"]
        while not problem.exhausted:
            X = rng.uniform(problem.lb, problem.ub, size=(n, problem.dim))
            problem.evaluate(X)
