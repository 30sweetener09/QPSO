# So sánh các phiên bản EAD-QPSO (Wilcoxon signed-rank ghép cặp theo lần chạy, α = 0.05)

Tạo bằng: python scripts/compare_ead_variants.py <suite> <D>. + / = / - là số hàm mà cấu hình bên trái tốt hơn / tương đương / kém hơn. Số lần chạy chung ghi trong ngoặc. ED-QPSO (thuật toán đề xuất, chốt 08/12/2026) là EAD-QPSO bỏ α thích nghi (cấu hình ablation EAD-A); EAD (đủ) và v2 (Lehmer) là các phiên bản không được chọn.

## cec2017 D=10

```
{'EAD (đủ)': 30, 'ED-QPSO': 30, 'QPSO': 30, 'v2 (Lehmer)': 30}
ED-QPSO      so với v2 (Lehmer)  (30 lần chạy chung): +  5  = 23  -  1
ED-QPSO      so với EAD (đủ)     (30 lần chạy chung): +  9  = 20  -  0
ED-QPSO      so với QPSO         (30 lần chạy chung): + 18  = 11  -  0
v2 (Lehmer)  so với EAD (đủ)     (30 lần chạy chung): +  5  = 22  -  2
v2 (Lehmer)  so với QPSO         (30 lần chạy chung): + 14  = 14  -  1
EAD (đủ)     so với QPSO         (30 lần chạy chung): + 14  =  9  -  6
```

## cec2022 D=10

```
{'EAD (đủ)': 30, 'ED-QPSO': 30, 'QPSO': 30, 'v2 (Lehmer)': 10}
ED-QPSO      so với v2 (Lehmer)  (10 lần chạy chung): +  2  = 10  -  0
ED-QPSO      so với EAD (đủ)     (30 lần chạy chung): +  3  =  8  -  1
ED-QPSO      so với QPSO         (30 lần chạy chung): +  3  =  9  -  0
v2 (Lehmer)  so với EAD (đủ)     (10 lần chạy chung): +  1  = 11  -  0
v2 (Lehmer)  so với QPSO         (10 lần chạy chung): +  1  = 11  -  0
EAD (đủ)     so với QPSO         (30 lần chạy chung): +  3  =  6  -  3
```
