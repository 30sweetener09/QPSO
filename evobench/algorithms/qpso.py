"""QPSO gốc (QPSO-Type 2-I, có mbest), đồng thời là lớp dùng chung cho cả họ QPSO.

Nguồn: J. Sun, W. Fang, X. Wu, V. Palade, W. Xu (2012). Quantum-Behaved Particle
Swarm Optimization: Analysis of Individual Particle Behavior and Parameter Selection.
Evolutionary Computation 20(3): 349-393.
- Điểm hút cục bộ: Eq. (7). Cập nhật vị trí: Eq. (35). Quy trình: Algorithm 1.
- α giảm tuyến tính 1.0 -> 0.5: công thức ở mục 4.2; mục 4.3 và Bảng 2 cho thấy
  đây là cặp giá trị tốt nhất của QPSO-Type 2-I. Muốn α cố định (bài báo: tốt nhất
  là 0.75) thì đặt alpha_start = alpha_end = 0.75.

Những chỗ khác với Algorithm 1 trong bài báo:
- Cập nhật đồng bộ: cả bầy được đánh giá trong một lô, cập nhật pbest/gbest, rồi
  mới sinh vị trí mới. Algorithm 1 cập nhật gbest ngay sau khi đánh giá từng hạt.
  Cách đồng bộ cho phép đánh giá theo lô và là cách cài đặt phổ biến. Mọi biến thể
  trong họ đều kế thừa lớp này, nên so sánh giữa chúng vẫn công bằng.
- α tính theo tỷ lệ FES đã dùng (problem.progress) thay cho n / n_max (quy ước nhóm).
- Nghiệm vượt biên được cắt về biên (clip): phần mô tả thuật toán trong bài không
  nêu cách xử lý biên.
- Kích thước bầy là PSO_FAMILY_POP_SIZE (quy ước nhóm); bài báo dùng M = 20.

Cách viết một biến thể: kế thừa QPSO, đăng ký tên mới, và chỉ ghi đè bước cần đổi.

    Bước          Mặc định                      Ví dụ biến thể ghi đè
    mbest         trung bình các pbest          Type 2-II (pbest của một hạt ngẫu nhiên)
    alpha         tuyến tính theo FES           Adaptive QPSO
    attractor     φ·P + (1-φ)·G                 GQPSO (điểm hút phân phối Gauss)
    sample        p ± α|X - C| ln(1/u)          Type 1 (dùng |X - p| thay |X - C|)
    after_update  không làm gì                  di cư, đột biến (vd Gong et al. 2024)
    repair        clip                          không đổi: cả họ dùng chung

Ví dụ (GQPSO, Sun et al. 2011, Eq. 15):

    @register("gqpso")
    class GQPSO(QPSO):
        def attractor(self, swarm, rng):
            p = super().attractor(swarm, rng)
            return rng.normal(p, np.abs(swarm.C - swarm.P))

Trạng thái riêng của biến thể (vd lịch sử α) lưu vào swarm, không lưu vào self:
một đối tượng thuật toán có thể được dùng cho nhiều lần chạy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from evobench import Optimizer, register, repair_bounds
from evobench.conventions import PSO_FAMILY_POP_SIZE


@dataclass(eq=False)
class Swarm:
    """Trạng thái bầy trong một lần chạy. Biến thể có thể gán thêm thuộc tính."""

    X: np.ndarray          # (N, D) vị trí hiện tại
    fX: np.ndarray         # (N,)   f(X)
    P: np.ndarray          # (N, D) pbest
    fP: np.ndarray         # (N,)   f(pbest)
    g: int                 # chỉ số hạt giữ gbest: gbest = P[g]
    improved: np.ndarray   # (N,) bool: hạt nào vừa cải thiện pbest ở lần đánh giá gần nhất
    iteration: int = 0     # số vòng lặp đã xong (không tính bước khởi tạo)
    C: np.ndarray | None = None  # (D,) mbest của vòng hiện tại

    @property
    def G(self) -> np.ndarray:
        """gbest, shape (D,)."""
        return self.P[self.g]

    @property
    def fG(self) -> float:
        return float(self.fP[self.g])

    @property
    def size(self) -> int:
        return len(self.X)


@register("qpso")
class QPSO(Optimizer):
    defaults = {"pop_size": PSO_FAMILY_POP_SIZE, "alpha_start": 1.0, "alpha_end": 0.5}

    def run(self, problem, rng):
        swarm = self.init_swarm(problem, rng)
        while not problem.exhausted:
            swarm.C = self.mbest(swarm, rng)
            alpha = self.alpha(swarm, problem)
            attractor = self.attractor(swarm, rng)
            X = self.sample(swarm, attractor, alpha, rng)
            X = self.repair(X, swarm, problem, rng)
            fX = problem.evaluate(X)
            self.update_bests(swarm, X, fX)
            self.after_update(swarm, problem, rng)

    # --- Các bước có thể ghi đè ------------------------------------------------
    def init_swarm(self, problem, rng) -> Swarm:
        """Vị trí ban đầu ngẫu nhiên đều trong miền; pbest = vị trí ban đầu."""
        n = self.params["pop_size"]
        X = rng.uniform(problem.lb, problem.ub, (n, problem.dim))
        fX = problem.evaluate(X)
        return Swarm(X=X, fX=fX, P=X.copy(), fP=fX.copy(), g=int(np.argmin(fX)),
                     improved=np.ones(n, dtype=bool))

    def mbest(self, swarm: Swarm, rng) -> np.ndarray:
        """C = trung bình pbest của cả bầy (định nghĩa sau Eq. 33). Tính một lần mỗi vòng."""
        return swarm.P.mean(axis=0)

    def alpha(self, swarm: Swarm, problem):
        """α giảm tuyến tính từ alpha_start về alpha_end theo FES (mục 4.2).

        Trả về một số thực, hoặc mảng (N, 1) nếu mỗi hạt có α riêng.
        """
        a_start, a_end = self.params["alpha_start"], self.params["alpha_end"]
        return a_end + (a_start - a_end) * (1.0 - problem.progress)

    def attractor(self, swarm: Swarm, rng) -> np.ndarray:
        """p = φ·P + (1-φ)·G, φ ~ U(0,1) riêng cho từng hạt và từng chiều (Eq. 7)."""
        phi = rng.random(swarm.P.shape)
        return phi * swarm.P + (1.0 - phi) * swarm.G

    def sample(self, swarm: Swarm, attractor: np.ndarray, alpha, rng) -> np.ndarray:
        """X = p ± α·|X - C|·ln(1/u), u ~ U(0,1), dấu + hoặc - với xác suất 0.5 (Eq. 35)."""
        shape = swarm.X.shape
        u = 1.0 - rng.random(shape)                 # u trong (0, 1] để ln(1/u) hữu hạn
        sign = np.where(rng.random(shape) < 0.5, 1.0, -1.0)
        return attractor + sign * alpha * np.abs(swarm.X - swarm.C) * -np.log(u)

    def repair(self, X: np.ndarray, swarm: Swarm, problem, rng) -> np.ndarray:
        """Cắt về biên. Cả họ QPSO dùng chung; chỉ đổi khi cả nhóm đồng ý."""
        return repair_bounds(X, problem.lb, problem.ub, "clip")

    def update_bests(self, swarm: Swarm, X: np.ndarray, fX: np.ndarray) -> None:
        """Cập nhật vị trí hiện tại, pbest, gbest và bộ đếm vòng (Eq. 4)."""
        improved = fX < swarm.fP
        swarm.X, swarm.fX = X, fX
        swarm.P[improved] = X[improved]
        swarm.fP[improved] = fX[improved]
        swarm.improved = improved
        swarm.g = int(np.argmin(swarm.fP))
        swarm.iteration += 1

    def after_update(self, swarm: Swarm, problem, rng) -> None:
        """Bước thêm sau mỗi vòng; mặc định không làm gì.

        Nếu bước này sinh nghiệm mới để thay pbest, phải đánh giá chúng qua
        problem.evaluate (có thể hết ngân sách ngay tại đó: cứ để BudgetExhausted
        lan ra ngoài).
        """
