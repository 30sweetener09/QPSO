# Báo cáo tiến độ — 08/12/2026, tối

Báo cáo này tổng kết toàn bộ phần việc của 4 thành viên đã làm tự động trong ngày 08/12, kể cả phiên tối sau khi anh/chị chọn phương án (b) và giao cho tôi tự quyết các việc còn lại. Mọi quyết định tôi tự đưa ra đều đảo ngược được (mục 5). Chưa có thao tác git nào, đúng yêu cầu "làm xong toàn bộ rồi mới đẩy lên git".

## 1. Tóm tắt

- **Thuật toán đề xuất đã chốt: ED-QPSO** (`ed_qpso`), tức EAD-QPSO bỏ α thích nghi (A). ED-QPSO = QPSO gốc + điểm hút ưu tú (E) + tinh chỉnh pbest kiểu DE (D). Code là một lớp con mỏng của EAD-QPSO và cho kết quả trùng từng bit với cấu hình ablation EAD-A (có test kiểm tra).
- **Đủ 13 thuật toán như kế hoạch.** Thuật toán thứ 13 là **DM-QPSO** (`dm_qpso`), cài theo Algorithm 2 của Gong et al. 2024 (tài liệu [2] trong slide đề xuất của nhóm, file PDF có sẵn trong thư mục dự án).
- **Bộ hàm CEC đã khớp code C chính thức khi chạy thật**, ở cả CEC2017 (29 hàm × 4 D) và CEC2022 (12 hàm × 2 D).
- **CEC2017 D=10 và CEC2022 D=10 đã xong đủ 30 lần chạy cho cả 13 thuật toán.** Ở cả hai bộ, ED-QPSO đứng thứ 5/13 theo hạng Friedman, sau đúng bốn thuật toán L-SHADE, CMA-ES, DE và CLPSO. ED-QPSO đứng đầu cả họ QPSO và PSO cổ điển. Trên CEC2017 D=10, nó hơn QPSO ở 18/29 hàm và hơn DM-QPSO ở 15/29 hàm, không kém hàm nào; trên CEC2022 D=10, nó cũng không kém QPSO hay DM-QPSO ở hàm nào (mục 4.1, 4.3).
- **Đã chốt mọi mục ⚠ còn lại** của QUY_UOC (giữ giá trị bản nháp) và giữ Adaptive QPSO hiện tại, kèm ghi chú hạn chế cần nêu trong báo cáo (mục 5).
- **Chiến dịch chính đang chạy nền** với 13 thuật toán, hiện ở CEC2022 D=20, dự kiến xong khoảng 07:00 sáng 09/12 (đo được: mỗi lượt 13 thuật toán × 12 hàm mất khoảng 18,5 phút, cần 30 lượt). Ablation đã đủ 30 lần chạy cho mọi cấu hình ở cả hai bộ hàm D=10 và cho cùng kết luận: E và D có ích, A gây hại (mục 4.2). Toàn bộ giao thức cần ít nhất khoảng 5 ngày máy trên máy này (ước lượng thô, mục 6).

## 2. Việc đã làm, theo phân công

| Thành viên | Hạng mục | Trạng thái |
|---|---|---|
| TV1 | Khung đánh giá `evobench/` (Problem đếm FES, runner song song, seed, kết quả JSON) | Xong |
| TV1 | Bộ hàm CEC2017 + CEC2022 viết lại từ code C chính thức (`evobench/cec.py`) | Xong; khớp code C khi chạy thật (mục 3) |
| TV1 | Thuật toán đề xuất ED-QPSO (`ed_qpso`) + ablation (`scripts/ablation.py`) | Xong; ablation đủ 30 lần chạy ở CEC2017 D=10 và CEC2022 D=10 |
| TV2 | GA, DE, PSO, QPSO gốc (lớp cơ sở cho cả họ QPSO) | Xong |
| TV3 | CLPSO, DMS-PSO, GWO (tự cài, không qua mealpy: mealpy không có DMS-PSO; tự cài GWO để lịch `a` chạy theo FES như quy ước) | Xong |
| TV4 | L-SHADE, CMA-ES (IPOP, thư viện cma), Adaptive QPSO, GQPSO | Xong |
| TV4 | DM-QPSO (Gong et al. 2024), thuật toán thứ 13 (`dm_qpso`) | Xong |
| TV4 | Thống kê, Wilcoxon, Friedman, đường hội tụ, boxplot (`evobench/analysis.py`) | Xong |
| Chung | Độ phức tạp tính toán T0/T1/T2 theo CEC (`evobench/complexity.py`) | Script xong; chưa đo chính thức (cần máy rảnh) |
| Chung | Theo dõi tiến độ (`python -m evobench.status`), chiến dịch (`scripts/campaign.sh`), so sánh phiên bản EAD (`scripts/compare_ead_variants.py`), đối chiếu code C (`scripts/verify_cec_dll.py`) | Xong |

Tham số của từng thuật toán ở [QUY_UOC.md](QUY_UOC.md) mục 5. Tổng cộng 241 test tự động, tất cả đều qua.

## 3. Bộ hàm CEC: opfunu tính sai, bản thay thế đã khớp code C

**opfunu 1.0.4 không khớp code C chính thức** của ban tổ chức (đã xác minh bằng số):

- CEC2017: opfunu bỏ F2 và đánh số lại, nhưng nạp file dịch chuyển/xoay theo số của chính nó, nên hàm Fk chính thức dùng dữ liệu của F(k−1).
- Công thức sai ở cả hai bộ: Rastrigin thiếu hệ số co giãn 5.12/100; Zakharov thiếu trọng số i; Schaffer F7, Lunacek bi-Rastrigin, Levy, Non-continuous Rastrigin khác bản C; trong hàm lai, Schwefel thiếu hệ số 1000/100.
- Hệ quả: CEC2022 chỉ có F2 đúng; CEC2017 chỉ có F1 đúng hoàn toàn. Kết quả chạy bằng opfunu không so được với các bài báo.

**Bộ hàm thay thế `evobench/cec.py`** chép đúng từng bước của code C, kể cả các "lỗi" đã thành một phần của bộ benchmark chính thức (Schaffer F7 dùng vectơ chưa xoay; bước làm tròn của Non-continuous Rastrigin mất tác dụng; Levy của CEC2017 có tối ưu tại o + M⁻¹·1 chứ không tại o).

**Đối chiếu trực tiếp với code C gốc khi chạy thật** (DLL build từ `cec17_test_func.cpp` và `cec22_test_func.cpp` chính thức, sau khi anh/chị cho phép). So trên 151 điểm mỗi trường hợp: 100 điểm ngẫu nhiên trong miền, 50 điểm gần tối ưu, và x\*.

- CEC2017, 29 hàm × D = 10/30/50/100: khớp. Sai lệch lớn nhất 1e-10, ở F10 D=100 tại x\*, nơi chính code C cũng cho E = 1.1e-10 do sai số làm tròn; mọi trường hợp khác ≤ 8.5e-14.
- CEC2022, 12 hàm × D = 10/20: khớp, sai lệch lớn nhất 4.1e-14.
- Code C cho E(x\*) = 0 tại vị trí tối ưu của bản NumPy, và mọi x\* đều nằm trong miền. Riêng F9 của CEC2022: mọi thuật toán đều dừng ở sai số khoảng 229 dù x\* nằm trong miền và cho E = 0. Vậy đây là tính chất của chính bộ hàm (cực tiểu địa phương rất khó thoát), không phải lỗi cài đặt.
- Bảng đầy đủ: [report/verify_cec2017_dll.md](report/verify_cec2017_dll.md), [report/verify_cec2022_dll.md](report/verify_cec2022_dll.md). Chạy lại sau mỗi lần sửa `cec.py`: `python scripts/verify_cec_dll.py --suite cec2017` (hoặc `cec2022`).

Các phép kiểm tra gián tiếp làm trước đó (f(x\*) = f\*, so với các hàm opfunu cài đúng, đánh giá cả lô) vẫn được giữ làm test tự động. Tốc độ: 0.3–16 µs mỗi điểm (opfunu: 77–483 µs).

## 4. Kết quả thực nghiệm

### 4.1 CEC2017 D=10: đủ 30 lần chạy, 13 thuật toán

Mọi bảng và hình ở [report/cec2017_D10/](report/cec2017_D10/): `stats_mean_std.md` (Mean và Std), `stats.csv` (Best/Worst/Mean/Std/Median/SR), `wilcoxon.csv`, `wilcoxon_summary.md`, `friedman.md`, `cpu_time.csv`, cùng đường hội tụ và boxplot cho F1, F5, F10, F13, F22, F30.

**Hạng Friedman trung bình** (theo Mean từng hàm, 29 hàm; χ² = 211.3, p = 1.5e-38):

| Hạng | Thuật toán | Hạng TB | | Hạng | Thuật toán | Hạng TB |
|---|---|---|---|---|---|---|
| 1 | L-SHADE | 2.64 | | 8 | AQPSO | 7.60 |
| 2 | CMA-ES | 3.24 | | 9 | DM-QPSO | 7.78 |
| 3 | CLPSO | 4.29 | | 10 | GQPSO | 9.91 |
| 4 | DE | 4.31 | | 11 | GA | 10.17 |
| 5 | **ED-QPSO (đề xuất)** | **5.53** | | 12 | PSO | 10.17 |
| 6 | DMS-PSO | 5.86 | | 13 | GWO | 12.00 |
| 7 | QPSO | 7.48 | | | | |

**ED-QPSO so với từng thuật toán** (Wilcoxon signed-rank ghép cặp theo lần chạy, α = 0.05; số hàm ED-QPSO tốt hơn / tương đương / kém hơn):

| QPSO | AQPSO | GQPSO | DM-QPSO | PSO | GA | GWO | DMS-PSO | CLPSO | DE | CMA-ES | L-SHADE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 18/11/0 | 20/9/0 | 23/5/1 | 15/14/0 | 24/5/0 | 25/4/0 | 26/3/0 | 11/15/3 | 10/12/7 | 6/6/17 | 1/9/19 | 1/6/22 |

**Nhận xét:**

- ED-QPSO hơn rõ mọi biến thể QPSO và PSO cổ điển và hầu như không thua hàm nào. Nó cũng hơn DMS-PSO (11/15/3). So với CLPSO, Wilcoxon nghiêng về ED-QPSO (10 hơn, 7 kém), còn hạng Friedman nghiêng về CLPSO (4.29 so với 5.53). Hai thước đo này khác nhau, nên báo cáo nên nêu cả hai.
- Khoảng cách tới L-SHADE, CMA-ES và DE vẫn lớn, tập trung ở các hàm xoay điều kiện xấu và hàm lai chứa chúng. Ví dụ sai số trung bình của ED-QPSO so với L-SHADE: F1 1.5e3 so với 0; F12 5.5e3 so với 53; F13 790 so với 3.9; F18 910 so với 0.2. Đây là điểm yếu cố hữu của QPSO, vốn lấy mẫu độc lập theo từng chiều. ED-QPSO đã giảm sai số ở bốn hàm này 1.5–13 lần so với QPSO, nhưng chưa đủ để đuổi kịp.
- **DM-QPSO tương đương QPSO** (DM-QPSO so với QPSO: hơn 1, tương đương 26, kém 2 hàm). Kết quả này khác với cải thiện lớn mà Gong et al. báo cáo trên CEC2020. Có thể giải thích như sau: bước di cư chỉ thay vị trí hiện tại của một hạt mỗi vòng, mà trong QPSO vị trí hiện tại chỉ quyết định độ dài bước |C − X| của hạt đó ở vòng sau. Bài cũng dùng cài đặt QPSO và ngân sách khác (2000 vòng × 40 hạt). Cách hiểu của nhóm ở các chỗ bài viết không rõ được ghi trong docstring `evobench/algorithms/dm_qpso.py`.
- **AQPSO**: ở 55% số lần chạy (476/870), pha "nổ" không kích hoạt và kết quả trùng hệt QPSO. QPSO so với AQPSO: hơn 7, tương đương 18, kém 4 hàm.
- **Thời gian CPU** mỗi lần chạy, trung bình 29 hàm (máy đang chạy song song nhiều việc, chỉ để tham khảo): GA 0.9 s, DE 1.0 s, PSO 1.3 s, QPSO 1.35 s, ED-QPSO 1.6 s (+17% so với QPSO), DM-QPSO 1.6 s, L-SHADE 1.8 s, CLPSO 6.8 s, CMA-ES 13.3 s. Bảng thời gian chính thức nên lấy từ `evobench.complexity` khi máy rảnh.

### 4.2 Ablation: vì sao chọn ED-QPSO

EAD-QPSO gồm ba thành phần thêm vào QPSO: (E) điểm hút ưu tú (pbest ngẫu nhiên trong 20% tốt nhất thay cho gbest), (A) α thích nghi theo lịch sử thành công, (D) tinh chỉnh pbest kiểu DE cho các hạt không cải thiện. ED-QPSO là cấu hình bỏ A (trong ablation gọi là EAD-A).

Ablation đủ 30 lần chạy cho mọi cấu hình, ở cả hai bộ hàm (chi tiết: [report/ablation_cec2017_D10.md](report/ablation_cec2017_D10.md), [report/ablation_cec2022_D10.md](report/ablation_cec2022_D10.md), [report/ead_variants.md](report/ead_variants.md)):

| ED-QPSO so với (Wilcoxon, + / = / −) | CEC2017 D=10 (29 hàm) | CEC2022 D=10 (12 hàm) |
|---|---|---|
| EAD bản đủ (E + A + D) | **9 / 20 / 0** | **3 / 8 / 1** |
| EAD bỏ E (chỉ A + D) | **22 / 7 / 0** | **9 / 3 / 0** |
| EAD bỏ D (chỉ E + A) | **19 / 10 / 0** | **8 / 4 / 0** |
| QPSO gốc | **18 / 11 / 0** | **3 / 9 / 0** |
| EAD v2 (A sửa bằng trung bình Lehmer) | 5 / 23 / 1 | 2 / 10 / 0 (10 lần chạy) |

| Hạng trung bình (Friedman, 5 cấu hình) | ED-QPSO | EAD bản đủ | QPSO | EAD bỏ D | EAD bỏ E |
|---|---|---|---|---|---|
| CEC2017 D=10 (p = 2e-9) | **1.71** | 2.45 | 2.91 | 3.69 | 4.24 |
| CEC2022 D=10 (p = 1.5e-4) | **1.88** | 2.25 | 2.96 | 3.25 | 4.67 |

Kết luận giống nhau ở cả hai bộ hàm: E và D đều có ích rõ (bỏ một trong hai thì kém hẳn), còn A gây hại (bỏ A thì tốt hơn). Kết quả các cấu hình nằm trong `results_ablation/`.

Lý do A gây hại: cơ chế dựa trên thành công ưu tiên bước nhỏ, vì bước nhỏ dễ cải thiện hơn. Do đó α trôi dần về giá trị nhỏ và bầy hội tụ sớm, thấy rõ ở các hàm tổng hợp F26, F28, F30.

Lưu ý phương pháp: CEC2017 D=10 là nơi đã dùng để chọn thiết kế, nên CEC2022 và các D lớn hơn là bằng chứng độc lập. CEC2022 D=10 cho cùng kết luận, dù so với QPSO phần lớn khác biệt là "tương đương" (3 hơn, 9 tương đương, 0 kém). Thí điểm 5 lần chạy ban đầu từng cho thấy v2 tốt hơn rõ, nhưng ưu thế đó biến mất khi tăng lên 10–30 lần chạy. Đây là lý do mọi kết luận trong báo cáo cuối phải dựa trên đủ 30 lần chạy.

Sửa lỗi trong lúc làm: hai script so sánh ablation từng quyết định hướng thắng/thua chỉ theo trung vị. Khi trung vị bằng nhau mà khác biệt có ý nghĩa, chúng luôn ghi "kém" cho bên trái, nên một số ô "−1" trong các bảng trước là sai (ví dụ ED-QPSO so với EAD bản đủ trên CEC2017 đúng ra là 9/20/0, không phải 8/20/1). Giờ cả ba nơi dùng chung một hàm `analysis.compare_pair` (trung vị bằng nhau thì xét trung bình), và có test bảo đảm hai chiều so sánh luôn ngược dấu. Bảng chính của `analysis.py` vốn đã dùng quy tắc đúng, nên không đổi.

### 4.3 CEC2022 D=10: đủ 30 lần chạy, 13 thuật toán

Bảng và hình ở [report/cec2022_D10/](report/cec2022_D10/), gồm đường hội tụ và boxplot cho F1, F4, F6, F9, F10, F12. Đây là bằng chứng độc lập, vì thiết kế của ED-QPSO được chọn trên CEC2017 D=10.

**Hạng Friedman trung bình** (12 hàm; χ² = 92.6, p = 1.6e-14): L-SHADE 2.92, CMA-ES 3.58, DE 4.00, CLPSO 4.00, **ED-QPSO 5.67**, DMS-PSO 6.17, QPSO 7.38, GQPSO 7.54, AQPSO 7.79, DM-QPSO 8.79, GA 10.33, PSO 10.42, GWO 12.42.

**ED-QPSO so với từng thuật toán** (Wilcoxon, + / = / −, 12 hàm):

| QPSO | AQPSO | GQPSO | DM-QPSO | PSO | GA | GWO | DMS-PSO | CLPSO | DE | CMA-ES | L-SHADE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3/9/0 | 5/6/1 | 4/7/1 | 5/7/0 | 9/3/0 | 8/4/0 | 10/2/0 | 2/8/2 | 4/4/4 | 1/5/6 | 1/6/5 | 0/4/8 |

Thứ hạng giống hệt CEC2017 D=10: ED-QPSO đứng thứ 5, sau đúng bốn thuật toán L-SHADE, CMA-ES, DE và CLPSO, và đứng đầu họ QPSO. ED-QPSO không thua QPSO, DM-QPSO, PSO, GA, GWO ở hàm nào; ngang DMS-PSO và CLPSO. DM-QPSO lại đứng sau QPSO, giống ở CEC2017.

### 4.4 Các bước còn lại

Chiến dịch đang chạy CEC2022 D=20 (bắt đầu 21:46 ngày 08/12; mỗi lượt 13 thuật toán × 12 hàm mất khoảng 18,5 phút, nên 30 lượt xong khoảng 07:00 sáng 09/12). Các bước còn lại theo thứ tự CEC2017 D=30, D=50, D=100. Khi xong mỗi (bộ hàm, D), chạy `python -m evobench.analysis --suite <bộ hàm> --dim <D> --plot-funcs ...` để ghi bảng và hình vào `report/<bộ hàm>_D<D>/`.

## 5. Quyết định tôi đã tự đưa ra (đều đảo ngược được)

Phiên tối, theo yêu cầu "hãy tự động quyết định và thực hiện mọi thứ":

1. **Tên và cách cài thuật toán đề xuất: ED-QPSO** (`ed_qpso`, file `evobench/algorithms/ed_qpso.py`). Tôi đặt tên mới thay vì đổi mặc định của `ead_qpso`, vì tên "EAD" chứa thành phần A đã bị bỏ, và để `ead_qpso` vẫn dùng được cho ablation. ED-QPSO dùng lại nguyên vẹn code E và D của EAD-QPSO. Một test bảo đảm hai bản trùng từng bit, và tôi đã xác nhận điều này trên dữ liệu CEC thật.
2. **Thuật toán thứ 13: DM-QPSO** (Gong et al. 2024), vì đây là tài liệu [2] trong slide đề xuất và là biến thể QPSO mới nhất trong danh sách. Tôi cài theo Algorithm 2 của bài, với N = 40 và α giảm tuyến tính 1 → 0.5, đúng như bài. Ba chỗ bài không nói rõ, tôi hiểu như sau:
   - khoảng cách Hamming giữa hai vectơ thực là số tọa độ khác nhau;
   - di cư thay vị trí hiện tại, không thay pbest;
   - α giảm theo FES thay vì theo số vòng.

   Nên có một thành viên đọc lại Algorithm 2 để xác nhận.
3. **Giữ Adaptive QPSO hiện tại**, vì không có bài gốc cụ thể. Báo cáo cuối cần nói rõ hai điều: ngưỡng do nhóm tự đặt, và pha nổ không kích hoạt ở 55% số lần chạy. Nếu nhóm tìm được bài cụ thể, chỉ cần sửa `aqpso.py` và chạy lại riêng `aqpso`.
4. **Chốt các mục ⚠ còn lại bằng giá trị bản nháp:** dừng sớm khi E < 10⁻⁸; N = 40 cho họ PSO/QPSO (trùng giá trị Gong et al. 2024 chọn qua phân tích độ nhạy); N của GA = 100, DE = 100, GWO = 30; CMA-ES dùng IPOP với σ0 = 50. Đổi bất kỳ giá trị nào bây giờ sẽ phải chạy lại phần chiến dịch đã xong.
5. **Đưa EAD-QPSO bản đủ và v2 ra khỏi `results/`**, sang `results_ablation/EAD/` và `results_ablation/ead_qpso_v2/`, để bảng chính có đúng 13 thuật toán. Các lần chạy trùng giữa chiến dịch và ablation đều trùng từng bit (386 tệp EAD, 290 tệp QPSO), nên được gộp lại. Nhờ vậy EAD bản đủ có đủ 30 lần chạy trên CEC2017 D=10.
6. **Dừng và khởi động lại chiến dịch với 13 thuật toán.** Các kết quả đã có của 11 thuật toán giữ nguyên (runner bỏ qua). Chiến dịch chạy bù ED-QPSO và DM-QPSO cho CEC2017 D=10 trước, rồi đi tiếp. Nhật ký cũ ở `logs/campaign_1.log`.
7. **Bổ sung ablation lên 30 lần chạy** cho mọi cấu hình ở CEC2017 D=10 và CEC2022 D=10 (chạy song song với chiến dịch, 3 tiến trình; đã xong).
8. Từ phiên chiều, vẫn giữ nguyên:
   - dùng bộ hàm NumPy thay cho opfunu;
   - giữ các "lỗi" của code C chính thức, vì mọi bài báo chạy code C đều chịu các lỗi này;
   - thứ tự chiến dịch: CEC2017 D=10 → CEC2022 D=10 → CEC2022 D=20 → CEC2017 D=30 → D=50 → D=100.

## 6. Việc cần nhóm làm

1. **Xem lại các quyết định ở mục 5**, nhất là cách hiểu DM-QPSO (ý 2) và Adaptive QPSO (ý 3).
2. **Chia việc chạy D=50 và D=100 cho máy của các thành viên.** Trên máy này (4 nhân), toàn bộ giao thức với 13 thuật toán cần ít nhất khoảng 5 ngày, trong đó D=100 chiếm hơn một nửa. Đây là ước lượng thô; tôi sẽ đo lại khi chiến dịch bắt đầu CEC2017 D=30. Kết quả mỗi lần chạy là một file riêng, và seed chỉ phụ thuộc (bộ hàm, hàm, D, lần chạy). Vì vậy có thể chia theo lần chạy rồi gộp bằng cách chép file, ví dụ:
   `python -m evobench.runner --algo qpso pso ga de clpso dms_pso gwo lshade cmaes aqpso gqpso dm_qpso ed_qpso --suite cec2017 --dims 100 --runs 0 1 2 3 4 5 6 7 8 9 --jobs 4`.
   Khi đó cột thời gian CPU không so được giữa các máy; bảng thời gian trong báo cáo nên lấy từ `evobench/complexity.py` chạy trên một máy.
3. **Đo độ phức tạp T0/T1/T2** (`python -m evobench.complexity --suite cec2017`) trên một máy rảnh, sau khi chiến dịch xong hoặc trên máy khác.
4. Viết báo cáo cuối và slide, dựa trên `report/` (mỗi bộ hàm và D một thư mục) và các bảng ablation.

## 7. Bước tiếp theo

- Chiến dịch tiếp tục chạy nền. Lệnh chạy lại hoặc tiếp tục: `bash scripts/campaign.sh > logs/campaign.log 2>&1` (bỏ qua các lần chạy đã có kết quả). Xem tiến độ: `python -m evobench.status`.
- Ghi lại bảng ablation khi cần: `python scripts/ablation.py --suite cec2017 --dim 10 --runs 30 --summary-only` (và `--suite cec2022`).
- Hướng cải tiến tiếp theo của ED-QPSO, nếu còn thời gian: các hàm xoay điều kiện xấu (F1, F12, F13, F18), ví dụ tăng tỷ lệ bước vi phân hoặc lấy mẫu theo hệ tọa độ thích nghi. Mọi thay đổi cần ablation với đủ 30 lần chạy và chỉ nên thử trên CEC2017 D=10, để giữ CEC2022 và các D lớn làm kiểm tra độc lập.
- Khi nhóm xác nhận mọi việc đã xong: khởi tạo git và đẩy lên.
