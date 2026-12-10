"""DM-QPSO: QPSO với chiến lược di cư theo độ đa dạng (diversity migration).

C. Gong, N. Zhou, S. Xia, S. Huang (2024), "Quantum particle swarm optimization algorithm
based on diversity migration strategy", Future Generation Computer Systems 157, 445-458,
doi:10.1016/j.future.2024.04.008. Tài liệu [2] trong slide đề xuất của nhóm.

Theo Algorithm 2 của bài: mỗi vòng là một vòng QPSO gốc (α giảm tuyến tính 1 -> 0.5,
mbest theo Eq. 9, N = 40 như mục 4.2.2), sau khi cập nhật pbest thì:
- tính khoảng cách Hamming trung bình của mỗi hạt tới các hạt khác (Eq. 18, trên pbest);
- F = sort(mean_H), count = số giá trị khác nhau của F;
- nếu count <= 2: vị trí hạt tệ nhất := vị trí hạt tốt nhất (X_worst = X_best);
  ngược lại: vị trí hạt có mean_H nhỏ nhất := vị trí hạt tốt nhất (X_minh = X_best).
  "Tốt nhất / tệ nhất" xếp theo f của vị trí hiện tại ([B, C] = sort[f(x_i)]).

Cách hiểu của nhóm ở những chỗ bài không nói rõ:
- Khoảng cách Hamming giữa hai vectơ thực = số tọa độ KHÁC NHAU (so bằng tuyệt đối), đúng
  định nghĩa ở mục 2.4. Hai pbest chỉ trùng tọa độ khi cùng bị cắt về biên (±100). Cả hai
  nhánh đều xảy ra thật: đo trên một lần chạy D=10, nhánh X_minh chiếm 15% số vòng ở
  CEC2017 F1, 91% ở CEC2017 F10 (tối ưu của Schwefel gần biên) và 34% ở CEC2022 F6.
- Di cư chỉ thay vị trí hiện tại X (không thay pbest, không tốn FES), như dòng 26/28 của
  Algorithm 2; ở vòng sau, hạt được thay dùng |C - X_best| làm độ dài bước.
- α giảm theo FES (problem.progress) thay vì theo số vòng, theo quy ước chung.
"""
import numpy as np

from evobench import register
from evobench.algorithms.qpso import QPSO


@register("dm_qpso")
class DMQPSO(QPSO):
    defaults = {**QPSO.defaults}

    def after_update(self, swarm, problem, rng):
        P = swarm.P
        n = len(P)
        # Khoảng cách Hamming trung bình của mỗi hạt tới n-1 hạt còn lại (Eq. 18, theo hạt).
        mean_h = (P[:, None, :] != P[None, :, :]).sum(axis=(1, 2)) / (n - 1)
        count = np.unique(mean_h).size
        order = np.argsort(swarm.fX, kind="stable")
        best = order[0]
        target = order[-1] if count <= 2 else int(np.argmin(mean_h))
        if target != best:
            swarm.X[target] = swarm.X[best]
            swarm.fX[target] = swarm.fX[best]
