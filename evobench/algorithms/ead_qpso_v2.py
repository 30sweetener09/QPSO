"""EAD-QPSO v2: ứng viên thay thế EAD-QPSO, KHÔNG được chọn (chỉ dùng cho ablation).

Khác EAD-QPSO đúng một điểm: ô nhớ α mới là trung bình LEHMER có trọng số của các α đã
giúp hạt cải thiện pbest, Σ w·α² / Σ w·α, thay cho trung bình cộng có trọng số Σ w·α.

Lý do: cơ chế dựa trên thành công thiên về bước nhỏ (bước nhỏ dễ cải thiện hơn), nên
trung bình cộng kéo α trôi dần về giá trị nhỏ và bầy hội tụ sớm (thấy rõ ở các hàm tổng
hợp CEC2017 F26, F28, F30). Trung bình Lehmer nghiêng về giá trị lớn; SHADE dùng nó cho F
vì đúng lý do này (Tanabe & Fukunaga 2013, IEEE CEC, mục III.B).

Kết quả (CEC2017 D=10, 29 hàm):
- Thí điểm 5 lần chạy (scripts/pilot_ead_v2.py): hạng trung bình theo Mean 2.16, so với
  2.67 của EAD-QPSO và 2.90 của QPSO (xếp hạng trong 4 cấu hình).
- 30 lần chạy (report/ead_variants.md), Wilcoxon: v2 so với EAD-QPSO hơn 5, tương đương
  22, kém 2 hàm; so với EAD-A (EAD-QPSO bỏ hẳn α thích nghi, dùng lịch α tuyến tính của
  QPSO) thì hơn 1, tương đương 23, kém 5 hàm. EAD-A có hạng tốt nhất và được chọn làm thuật
  toán đề xuất dưới tên ED-QPSO (ngày 08/12/2026); v2 KHÔNG được chọn và chỉ giữ cho ablation.
"""
import numpy as np

from evobench import register
from evobench.algorithms.ead_qpso import EADQPSO


@register("ead_qpso_v2")
class EADQPSOv2(EADQPSO):
    @staticmethod
    def _memory_mean(w, a):
        return float(np.sum(w * a * a) / np.sum(w * a))
