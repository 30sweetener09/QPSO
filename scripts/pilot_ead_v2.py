"""Thí điểm biến thể EAD-QPSO v2 (KHÔNG thuộc chiến dịch chính).

v2-L : bộ nhớ α cập nhật bằng trung bình Lehmer có trọng số (Σw·a²/Σw·a), như SHADE dùng
       cho F để chống trôi về giá trị nhỏ (hội tụ sớm).
v2-LF: như v2-L, thêm cận dưới α theo lịch: α_i >= α_lịch(progress) - 0.25.

Kết quả ghi vào results_ablation/<tên>/ để so cùng QPSO và EAD của script ablation.
    python scripts/pilot_ead_v2.py [số tiến trình] [số lần chạy]     (mặc định 2, 5)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from evobench import register  # noqa: E402
from evobench.algorithms.ead_qpso import EADQPSO  # noqa: E402


@register("ead_v2_lehmer")
class EADLehmer(EADQPSO):
    def update_bests(self, swarm, X, fX):
        gain = np.maximum(swarm.fP - fX, 0.0)
        alpha_flag = self.params["adaptive_alpha"]
        self.params["adaptive_alpha"] = False          # gọi bản QPSO, tự cập nhật bộ nhớ
        try:
            super().update_bests(swarm, X, fX)
        finally:
            self.params["adaptive_alpha"] = alpha_flag
        if alpha_flag and swarm.improved.any():
            w = gain[swarm.improved]
            a = swarm.alpha_used[swarm.improved]
            w = w / w.sum() if w.sum() > 0 else np.full(len(a), 1.0 / len(a))
            swarm.alpha_memory[swarm.memory_pos] = float(np.sum(w * a * a) / np.sum(w * a))
            swarm.memory_pos = (swarm.memory_pos + 1) % self.params["memory_size"]


@register("ead_v2_lehmer_floor")
class EADLehmerFloor(EADLehmer):
    def alpha(self, swarm, problem):
        a = super().alpha(swarm, problem)
        p = self.params
        sched = p["alpha_end"] + (p["alpha_start"] - p["alpha_end"]) * (1 - problem.progress)
        a = np.maximum(a, sched - 0.25)
        swarm.alpha_used = a[:, 0]
        return a


if __name__ == "__main__":
    from evobench import runner
    jobs = sys.argv[1] if len(sys.argv) > 1 else "2"
    n_runs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    for name in ("ead_v2_lehmer", "ead_v2_lehmer_floor"):
        runner.main(["--algo", name, "--suite", "cec2017", "--dims", "10",
                     "--runs", *map(str, range(n_runs)), "--jobs", jobs,
                     "--out", str(ROOT / "results_ablation" / name)])
