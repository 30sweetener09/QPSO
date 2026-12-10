# Ablation EAD-QPSO, cec2022 D=10, 30-30 lần chạy mỗi hàm

EAD: bản đủ (E + A + D). EAD-E: bỏ điểm hút ưu tú; EAD-A: bỏ α thích nghi; EAD-D: bỏ tinh chỉnh DE. **EAD-A chính là ED-QPSO, thuật toán đề xuất** (chốt 08/12/2026; `ed_qpso` trùng từng bit với cấu hình này).

## Hạng trung bình (theo sai số trung bình từng hàm, nhỏ hơn là tốt hơn)

| config | hạng trung bình |
|---|---|
| EAD-A | 1.875 |
| EAD | 2.250 |
| QPSO | 2.958 |
| EAD-D | 3.250 |
| EAD-E | 4.667 |

Friedman: chi2 = 22.70, p = 0.000145

## Wilcoxon signed-rank (α = 0.05), ghép cặp theo lần chạy

+ : cấu hình bên trái tốt hơn, = : tương đương, - : kém hơn (số hàm)

### ED-QPSO (EAD-A) so với từng cấu hình

| EAD-A so với | + | = | - |
|---|---|---|---|
| QPSO | 3 | 9 | 0 |
| EAD | 3 | 8 | 1 |
| EAD-E | 9 | 3 | 0 |
| EAD-D | 8 | 4 | 0 |

### EAD bản đủ so với từng cấu hình

| EAD so với | + | = | - |
|---|---|---|---|
| QPSO | 3 | 6 | 3 |
| EAD-E | 11 | 1 | 0 |
| EAD-A | 1 | 8 | 3 |
| EAD-D | 5 | 7 | 0 |

## Sai số trung bình

| fid | QPSO | EAD | EAD-E | EAD-A | EAD-D |
|---|---|---|---|---|---|
| 1 | 0.000E+00 | 4.002E-09 | 2.594E+01 | 0.000E+00 | 3.968E-02 |
| 2 | 5.422E+00 | 3.649E+00 | 1.376E+01 | 6.324E+00 | 4.853E+00 |
| 3 | 0.000E+00 | 1.006E-04 | 4.574E-03 | 0.000E+00 | 3.174E-03 |
| 4 | 5.839E+00 | 4.278E+00 | 8.059E+00 | 4.046E+00 | 4.516E+00 |
| 5 | 2.984E-03 | 3.843E-02 | 1.006E+00 | 0.000E+00 | 8.727E-01 |
| 6 | 2.206E+03 | 2.836E+01 | 7.788E+02 | 6.265E+01 | 1.054E+03 |
| 7 | 1.059E+01 | 8.575E+00 | 1.574E+01 | 9.586E+00 | 1.248E+01 |
| 8 | 1.831E+01 | 1.176E+01 | 1.585E+01 | 1.312E+01 | 1.467E+01 |
| 9 | 2.293E+02 | 2.293E+02 | 2.309E+02 | 2.293E+02 | 2.293E+02 |
| 10 | 1.374E+02 | 1.402E+02 | 1.711E+02 | 1.288E+02 | 1.368E+02 |
| 11 | 1.385E+02 | 8.393E+01 | 1.185E+02 | 1.118E+02 | 8.015E+01 |
| 12 | 1.644E+02 | 1.657E+02 | 1.693E+02 | 1.647E+02 | 1.658E+02 |
