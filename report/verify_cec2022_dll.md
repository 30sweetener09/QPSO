# Đối chiếu bản NumPy với code C chính thức của CEC2022 (DLL)

Tạo bằng `python scripts/verify_cec_dll.py --suite cec2022`. Mỗi ô: sai lệch tương đối lớn nhất của sai số E trên 151 điểm (100 ngẫu nhiên, 50 gần tối ưu, x*; tại x* là sai lệch tuyệt đối); ngưỡng chấp nhận 1e-09.

| Hàm | D=10 | D=20 |
|---|---|---|
| F1 | 2.0e-14 | 1.1e-14 |
| F2 | 1.1e-15 | 3.9e-14 |
| F3 | 1.1e-15 | 1.0e-15 |
| F4 | 1.3e-15 | 7.9e-15 |
| F5 | 2.6e-14 | 2.1e-14 |
| F6 | 5.0e-16 | 4.7e-16 |
| F7 | 2.8e-15 | 8.9e-15 |
| F8 | 3.4e-15 | 3.5e-15 |
| F9 | 1.6e-14 | 6.0e-15 |
| F10 | 1.2e-14 | 1.0e-14 |
| F11 | 8.7e-16 | 4.0e-15 |
| F12 | 8.2e-15 | 4.1e-14 |

Sai lệch lớn nhất trên mọi trường hợp: 4.14e-14. Mọi trường hợp khớp.
