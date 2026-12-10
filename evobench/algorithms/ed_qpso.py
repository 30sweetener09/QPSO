"""ED-QPSO: THUẬT TOÁN ĐỀ XUẤT của nhóm (chốt ngày 08/12/2026).

ED-QPSO = QPSO gốc + điểm hút ưu tú (E) + tinh chỉnh vi phân (D). Đây là EAD-QPSO bỏ
cơ chế α thích nghi (A): ablation trên CEC2017 D=10 và CEC2022 D=10 cho thấy A gây hại,
còn bỏ A (giữ lịch α tuyến tính 1.0 -> 0.5 của QPSO) cho cấu hình tốt nhất
(report/ablation_*.md, BAO_CAO_TIEN_DO.md mục 4.2).

1. Điểm hút ưu tú (E, `elite_attractor`): p = φ·P_i + (1-φ)·P_e, với P_e là pbest của một
   hạt ngẫu nhiên trong nhóm elite_frac tốt nhất (thay cho gbest của QPSO gốc), theo ý
   tưởng "current-to-pbest" của JADE (Zhang & Sanderson 2009, IEEE TEC 13(5)).
2. Tinh chỉnh vi phân (D, `de_refine`): hạt nào không cải thiện pbest ở vòng này được thử
   một bước v = P_i + F(P_e - P_i) + F(P_r1 - P_r2) trên pbest của nó, lai ghép nhị phân
   với CR; nhận v nếu tốt hơn pbest. Bước này tốn thêm FES (tính vào ngân sách).

Mã nguồn của E và D nằm ở EADQPSO (ead_qpso.py) và được dùng lại nguyên vẹn; lớp này chỉ
bỏ A, tức dùng alpha() và update_bests() của QPSO gốc. Vì vậy ED-QPSO cho kết quả trùng
từng bit với cấu hình ablation "EAD-A" (`ead_qpso` với adaptive_alpha=false) trên cùng seed
(tests/test_algorithms.py kiểm tra điều này). Hai cờ còn lại dùng cho ablation.
"""
from evobench import register
from evobench.algorithms.ead_qpso import EADQPSO
from evobench.algorithms.qpso import QPSO


@register("ed_qpso")
class EDQPSO(EADQPSO):
    defaults = {**QPSO.defaults,
                "elite_attractor": True, "elite_frac": 0.2,
                "de_refine": True, "F": 0.5, "CR": 0.9}

    # Bỏ A: lịch α tuyến tính và cập nhật pbest/gbest của QPSO gốc.
    alpha = QPSO.alpha
    update_bests = QPSO.update_bests
