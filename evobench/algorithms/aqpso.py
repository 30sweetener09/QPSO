"""Adaptive QPSO: α điều khiển theo độ đa dạng của bầy (diversity-guided).

Nhóm không có bài báo gốc cụ thể cho "Adaptive QPSO"; ngày 08/12/2026 đã chốt giữ bản
này. Bản này theo ý tưởng QPSO hướng đa dạng của J. Sun, W. Xu, W. Fang (2006), "A
diversity-guided quantum-behaved particle swarm optimization algorithm" (SEAL 2006), và
mô tả trong biên bản họp ("α thích nghi dựa trên trạng thái hội tụ của quần thể"). Các
ngưỡng d_low, d_high và alpha_explode do nhóm tự chọn, KHÔNG lấy từ bài gốc; báo cáo cần
nói rõ điều này. Ở CEC2017 D=10 (30 lần chạy), pha nổ không kích hoạt ở 55% số lần chạy,
và khi đó kết quả trùng hệt QPSO.

Cơ chế:
- Độ đa dạng d = trung bình_i ||X_i - C|| / L, với L = độ dài đường chéo miền tìm kiếm.
- Pha hút (mặc định): α theo lịch tuyến tính 1.0 -> 0.5 như QPSO gốc.
- Khi d < d_low: chuyển sang pha nổ với α = alpha_explode > e^γ ≈ 1.781, để vị trí hạt
  phân kỳ (Sun et al. 2012, mục 3) và bầy lan rộng ra.
- Khi d > d_high: quay lại pha hút.
- 10% ngân sách cuối không vào pha nổ, để khai thác.
"""
import numpy as np

from evobench import register
from evobench.algorithms.qpso import QPSO


@register("aqpso")
class AdaptiveQPSO(QPSO):
    defaults = {**QPSO.defaults, "d_low": 1e-3, "d_high": 0.05, "alpha_explode": 2.0,
                "final_phase": 0.1}

    def alpha(self, swarm, problem):
        p = self.params
        diag = np.linalg.norm(problem.ub - problem.lb)
        diversity = float(np.mean(np.linalg.norm(swarm.X - swarm.C, axis=1))) / diag
        exploding = getattr(swarm, "exploding", False)
        if problem.progress >= 1.0 - p["final_phase"]:
            exploding = False
        elif exploding and diversity > p["d_high"]:
            exploding = False
        elif not exploding and diversity < p["d_low"]:
            exploding = True
        swarm.exploding = exploding
        swarm.diversity = diversity
        return p["alpha_explode"] if exploding else super().alpha(swarm, problem)
