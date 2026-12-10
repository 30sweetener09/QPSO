"""EAD-QPSO: bản đầu của thuật toán đề xuất; nay chỉ dùng cho ablation (thuật toán đề xuất là ED-QPSO, ed_qpso.py).

Ba thành phần, mỗi thành phần nhắm vào một điểm yếu của QPSO gốc (slide đề xuất, mục 1):

1. Điểm hút ưu tú (E, `elite_attractor`). QPSO gốc luôn kéo hạt về đoạn pbest-gbest;
   khi gbest rơi vào cực trị địa phương, cả bầy bị kéo theo. Ở đây
   p = φ·P_i + (1-φ)·P_e, với P_e là pbest của một hạt ngẫu nhiên trong nhóm q tốt nhất
   (ý tưởng "current-to-pbest" của JADE: Zhang & Sanderson 2009, IEEE TEC 13(5)).

2. α thích nghi theo lịch sử thành công (A, `adaptive_alpha`). QPSO nhạy với α. Mỗi hạt
   lấy α_i ~ N(M_α[r], 0.1), cắt về [alpha_min, alpha_max] (alpha_max < e^γ ≈ 1.781 để
   vị trí hạt bị chặn, Sun et al. 2012). Bộ nhớ M_α gồm H ô, khởi tạo 0.75 (α cố định
   tốt nhất của QPSO-Type 2-I, Sun et al. 2012, Bảng 2), cập nhật bằng trung bình có
   trọng số theo mức cải thiện của các α đã giúp hạt cải thiện pbest (cơ chế bộ nhớ của
   SHADE: Tanabe & Fukunaga 2013).

3. Tinh chỉnh vi phân (D, `de_refine`). QPSO lấy mẫu độc lập từng chiều, nên yếu trên hàm
   bị xoay (không tách được). Hạt nào không cải thiện pbest ở vòng này được thử thêm một
   bước vi phân trên pbest của nó: v = P_i + F(P_e - P_i) + F(P_r1 - P_r2), lai ghép nhị
   phân với CR; nhận v nếu tốt hơn pbest. Bước này tốn thêm FES (tính vào ngân sách).

Mọi phần khác (mbest, lấy mẫu, xử lý biên, cập nhật pbest/gbest) kế thừa QPSO gốc.
Các cờ elite_attractor, adaptive_alpha, de_refine dùng cho thí nghiệm ablation.
"""
import numpy as np

from evobench import register, repair_bounds
from evobench.algorithms.qpso import QPSO


@register("ead_qpso")
class EADQPSO(QPSO):
    defaults = {**QPSO.defaults,
                "elite_attractor": True, "elite_frac": 0.2,
                "adaptive_alpha": True, "memory_size": 5, "alpha_init": 0.75,
                "alpha_sd": 0.1, "alpha_min": 0.3, "alpha_max": 1.2,
                "de_refine": True, "F": 0.5, "CR": 0.9}

    # --- 1. Điểm hút ưu tú ------------------------------------------------------
    def _elite(self, swarm, rng):
        n_elite = max(2, int(np.ceil(self.params["elite_frac"] * swarm.size)))
        top = np.argsort(swarm.fP)[:n_elite]
        return swarm.P[top[rng.integers(0, n_elite, swarm.size)]]

    def attractor(self, swarm, rng):
        if not self.params["elite_attractor"]:
            return super().attractor(swarm, rng)
        phi = rng.random(swarm.P.shape)
        return phi * swarm.P + (1.0 - phi) * self._elite(swarm, rng)

    # --- 2. α thích nghi ----------------------------------------------------------
    def alpha(self, swarm, problem):
        p = self.params
        if not p["adaptive_alpha"]:
            return super().alpha(swarm, problem)
        if not hasattr(swarm, "alpha_memory"):
            swarm.alpha_memory = np.full(p["memory_size"], p["alpha_init"])
            swarm.memory_pos = 0
        rng = swarm.rng
        slot = rng.integers(0, p["memory_size"], swarm.size)
        a = np.clip(rng.normal(swarm.alpha_memory[slot], p["alpha_sd"]),
                    p["alpha_min"], p["alpha_max"])
        swarm.alpha_used = a
        return a[:, None]

    def init_swarm(self, problem, rng):
        swarm = super().init_swarm(problem, rng)
        swarm.rng = rng  # alpha() không nhận rng; lưu vào swarm, không lưu vào self
        return swarm

    def update_bests(self, swarm, X, fX):
        gain = np.maximum(swarm.fP - fX, 0.0)
        super().update_bests(swarm, X, fX)
        if self.params["adaptive_alpha"] and swarm.improved.any():
            w = gain[swarm.improved]
            a = swarm.alpha_used[swarm.improved]
            w = w / w.sum() if w.sum() > 0 else np.full(len(a), 1.0 / len(a))
            swarm.alpha_memory[swarm.memory_pos] = self._memory_mean(w, a)
            swarm.memory_pos = (swarm.memory_pos + 1) % self.params["memory_size"]

    @staticmethod
    def _memory_mean(w, a):
        """Trung bình có trọng số của các α thành công (ead_qpso_v2 thay bằng Lehmer)."""
        return float(np.sum(w * a))

    # --- 3. Tinh chỉnh vi phân --------------------------------------------------
    def after_update(self, swarm, problem, rng):
        p = self.params
        if not p["de_refine"] or problem.exhausted:
            return
        idx = np.flatnonzero(~swarm.improved)
        if idx.size == 0:
            return
        n, d = swarm.size, problem.dim
        elite = self._elite(swarm, rng)[idx]
        r1 = rng.integers(0, n, idx.size)
        r2 = rng.integers(0, n, idx.size)
        Pi = swarm.P[idx]
        V = Pi + p["F"] * (elite - Pi) + p["F"] * (swarm.P[r1] - swarm.P[r2])
        cross = rng.random((idx.size, d)) < p["CR"]
        cross[np.arange(idx.size), rng.integers(0, d, idx.size)] = True
        U = repair_bounds(np.where(cross, V, Pi), problem.lb, problem.ub, "clip")
        fU = problem.evaluate(U)
        better = fU < swarm.fP[idx]
        j = idx[better]
        swarm.P[j], swarm.fP[j] = U[better], fU[better]
        swarm.X[j], swarm.fX[j] = U[better], fU[better]
        swarm.g = int(np.argmin(swarm.fP))
