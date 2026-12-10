### **Phân công nhiệm vụ chi tiết cho 4 thành viên**

#### **Thành viên 1: Trưởng nhóm kỹ thuật & Thuật toán đề xuất (Core & Framework Lead)**

* **Nhiệm vụ chính:**  
  * Xây dựng **khung đánh giá chung (Evaluation Framework)**: Tích hợp thư viện hàm CEC (CEC2017/CEC2022), thiết lập cơ chế tự động chạy 30 lần độc lập, quản lý ngân sách đánh giá hàm (FES) và lưu file log kết quả (định dạng .csv hoặc .json).  
  * Trực tiếp code và tinh chỉnh **Thuật toán cải tiến của nhóm** (ví dụ: QPSO kết hợp học tăng cường hoặc cơ chế thích nghi mới).  
* **Sản phẩm bàn giao:** Khung chạy thực nghiệm chuẩn hóa cho cả nhóm và module code của thuật toán đề xuất.

#### **Thành viên 2: Nhóm Baseline Cổ điển & Cơ bản (Classic Metaheuristics)**

* **Nhiệm vụ chính:**  
  * Cài đặt hoặc tích hợp 4 thuật toán cơ bản: **GA (Genetic Algorithm)**, **DE (Differential Evolution)**, **Standard PSO**, và **Original QPSO**.  
  * Đảm bảo các tham số cơ bản (như $Pc,Pm$ của GA, $F,CR$ của DE, $w,{c}_{1},{c}_{2}$ của PSO) chuẩn xác theo tài liệu gốc.  
* **Sản phẩm bàn giao:** Chạy thành công 4 thuật toán này trên CEC, xuất kết quả mẫu để kiểm tra tính đúng đắn của khung đánh giá do Thành viên 1 thiết lập.

#### **Thành viên 3: Nhóm Bầy đàn & Tiến hóa Nâng cao (Advanced Swarm & Evolution)**

* **Nhiệm vụ chính:**  
  * Cài đặt hoặc tích hợp 3 thuật toán: **CLPSO**, **DMS-PSO**, và **GWO**.  
  * *Mẹo tiết kiệm thời gian:* Có thể tận dụng các thư viện mã nguồn mở uy tín như **Mealpy** trong Python để gọi sẵn GWO, CLPSO, DMS-PSO, giúp tiết kiệm 70-80% thời gian code thủ công.  
* **Sản phẩm bàn giao:** Module hoàn chỉnh cho 3 thuật toán này và bảng kiểm thử kết quả ở chiều thấp ($D=10$).

#### **Thành viên 4: Nhóm "Sát thủ" & Biến thể QPSO (Gold Standards & QPSO Variants)**

* **Nhiệm vụ chính:**  
  * Cài đặt hoặc tích hợp 4 thuật toán nặng ký còn lại: **L-SHADE**, **CMA-ES** (dùng thư viện cma), **Adaptive QPSO**, và **GQPSO**.  
  * Chịu trách nhiệm viết script Python tự động **tính toán thống kê** (Mean, Std, Median), chạy **kiểm định Wilcoxon**, vẽ **đường hội tụ thang log theo FES**, và vẽ **Boxplot** cho các hàm đại diện.  
* **Sản phẩm bàn giao:** Module cho nhóm thuật toán nâng cao \+ Toàn bộ script trực quan hóa biểu đồ và bảng thống kê cho báo cáo.

Dataset: 

- CEC 2017 (30 functions total) D \= 10, 30, 50, 100, bỏ F2  
- CEC 2022 (12 functions total) D \= 10, 20

Thuật toán PSO, cải tiến từ Quantum PSO:

- Nói về PSO, Quantum PSO (and các thuật toán khác của PSO)  
- Một số thuật toán cải tiến từ Quantum PSO  
- Đề xuất cải tiến mới 

## Giao thức đánh giá chuẩn:

|  | CEC2017 | CEC2022 |
| ----- | ----- | ----- |
| Số hàm | 29 bài toán (bỏ F2), D \= 10, 30, 50, 100, ngân sách 10⁴×D lần đánh giá | 12 bài toán, D \= 10 và 20, ngân sách 2×10⁵ (D=10) và 10⁶ (D=20) |
| Số lần chạy | 30 lần chạy độc lập | 30 lần chạy độc lập |
| Miền tìm kiếm | \[−100, 100\]^D | \[−100, 100\]^D |
| Sai số | f(x) − f\*; giá trị dưới 10⁻⁸ coi như đã tìm được tối ưu | như vậy |

 

## 

## Các thuật toán lựa chọn làm baseline

**Đại diện tiến hóa cổ điển:** **GA** (Genetic Algorithm) và **DE** (Differential Evolution) \- Bắt buộc phải có trong mọi môn tính toán tiến hóa để làm mốc đối chứng cơ bản.

**Họ nhà Bầy đàn & PSO:** **PSO**, **CLPSO**, **DMS-PSO** (Dynamic Multi-Swarm PSO \- giải quyết cực tốt việc đa dạng hóa quần thể bằng cách chia nhỏ đàn), và **GWO**. Sự có mặt của DMS-PSO giúp bạn đối chiếu rất mạnh với các chiến lược chia cụm.

**Chuẩn mực vàng (Gold Standard):** **CMA-ES** và **L-SHADE**. Đây là hai "sát thủ" trên các bộ benchmark CEC. Nếu thuật toán cải tiến của nhóm bạn đấu lại hoặc vượt qua được L-SHADE và CMA-ES, điểm số môn học của nhóm sẽ đạt mức tuyệt đối.

**Trọng tâm đề tài (QPSO & Các biến thể):** **QPSO**, **Adaptive QPSO**, và **GQPSO**. Điều này cho thấy nhóm đã nghiên cứu rất sâu vào nhánh QPSO, bóc tách được các hướng cải tiến từ trọng tâm phân phối xác suất (GQPSO) đến cơ chế tự thích nghi (Adaptive QPSO).

### **Tham số riêng theo từng nhóm thuật toán**

#### **Nhóm PSO & Các biến thể (PSO, CLPSO, DMS-PSO)**

* **Standard PSO:**  
  * Hệ số quán tính ($w$): Thường giảm tuyến tính từ $0.9$ xuống $0.4$.  
  * Hệ số gia tốc nhận thức và xã hội (${c}_{1},{c}_{2}$): Thường đặt mặc định ${c}_{1}={c}_{2}=2.0$ hoặc dùng dạng thích nghi (${c}_{1}$ giảm, ${c}_{2}$ tăng).  
* **CLPSO (Comprehensive Learning PSO):**  
  * Xác suất học tập cho từng chiều ($Pc$): Mỗi hạt có một xác suất $P{c}_{i}$ khác nhau (thường phân phối từ $0.05$ đến $0.5$).  
  * Khoảng làm tươi (refresh gap $m$): Số thế hệ để cập nhật lại danh sách học tập exemplar.  
* **DMS-PSO (Dynamic Multi-Swarm PSO):**  
  * Số lượng các bầy con (sub-swarms): Thường chia quần thể thành 3-5 bầy nhỏ.  
  * Tần suất tái cấu trúc bầy ($refreshinterval릭터$): Sau bao nhiêu thế hệ thì các bầy con hòa nhập và chia lại ngẫu nhiên.

#### **Nhóm QPSO & Cải tiến (QPSO, Adaptive QPSO, GQPSO)**

* **QPSO gốc:**  
  * Hệ số co giãn ($\alpha$ \- Contraction-Expansion coefficient): Là tham số quan trọng nhất của QPSO. Thường được cho giảm phi tuyến tính từ $1.0$ xuống $0.5$ hoặc $0.2$ theo số thế hệ.  
* **Adaptive QPSO & GQPSO:**  
  * Các thông số kiểm soát tốc độ thích nghi của $\alpha$ dựa trên trạng thái hội tụ của quần thể.  
  * **GQPSO:** Độ lệch chuẩn ($\sigma$) của hàm phân phối chuẩn hóa (Gaussian attractor) để định hướng vùng tìm kiếm tinh vi quanh điểm hấp dẫn.

#### **Nhóm Tiến hóa cổ điển & Hiện đại (GA, DE, L-SHADE)**

* **GA (Genetic Algorithm):**  
  * Tỷ lệ lai ghép (${p}_{c}$): Thường từ $0.8$ đến $0.95$.  
  * Tỷ lệ đột biến (${p}_{m}$): Thường rất nhỏ, khoảng $\frac{1}{D}$ hoặc $0.01$.  
  * Phương pháp chọn lọc: Tournament selection hoặc Roulette wheel.  
* **DE (Differential Evolution):**  
  * Hệ số khuếch đại sai số ($F$): Thường gán cố định quanh $0.5$ hoặc $0.8$.  
  * Tỷ lệ lai ghép ($CR$): Thường trong khoảng $[0.5,0.9]$.  
  * Chiến lược DE: Ví dụ DE/rand/1/bin hoặc DE/best/1/bin.  
* **L-SHADE (Phiên bản tự thích nghi siêu đỉnh):**  
  * Ưu điểm lớn nhất là **tự động thích nghi** tham số $F$ và $CR$ thông qua lịch sử lưu trữ (Memory size $H$). Bạn không cần chỉnh tay nhiều, nhưng phải cấu hình đúng kích thước bộ nhớ lịch sử ($H=5$ hoặc $6$) và cơ chế giảm dần kích thước quần thể (Linear Population Size Reduction \- LSR) theo chuẩn của tác giả.

#### **Nhóm Bầy đàn sinh thái & Toán học (GWO, CMA-ES)**

* **GWO (Grey Wolf Optimizer):**  
  * Hệ số hội tụ $a$: Giảm tuyến tính từ $2$ xuống $0$ qua các thế hệ. (Ít siêu tham số phải tinh chỉnh nhất, rất thân thiện khi cài đặt).  
* **CMA-ES (Covariance Matrix Adaptation Evolution Strategy):**  
  * Bước nhảy ban đầu (${\sigma }_{0}$): Phải được cài đặt phù hợp với miền tìm kiếm (ví dụ: với miền $[-100,100]$, ${\sigma }_{0}$ thường chọn bằng $1/3$ hoặc $1/2$ độ rộng miền, tức khoảng $30$ hoặc $50$).  
  * *Mẹo:* Nên sử dụng gói thư viện chuẩn cma trên Python thay vì tự code thủ công vì ma trận hiệp phương sai của CMA-ES có toán học cực kỳ phức tạp.

## 

## Thống kê và tính toán

### 1\. Các chỉ số thống kê mô tả (Descriptive Statistics)

Cho mỗi hàm và mỗi chiều $D$, tính toán trên 30 lần chạy:

* Best (Sai số tốt nhất): Đánh giá khả năng tìm tới nghiệm tối ưu nhất của thuật toán trong 30 lần đó  
* Worst (Sai số tệ nhất): Đánh giá giới hạn dưới của thuật toán khi gặp trường hợp xui xẻo/bẫy cực trị địa phương trong 30 lần đó  
* Mean (Sai số trung bình): $\mu =\frac{1}{30}\sum\limits_{i=1}^{30}{E}_{i}$ — Chỉ số chính để đánh giá hiệu suất tổng quan.  
* Std / SD (Độ lệch chuẩn): $\sigma =\sqrt{\frac{1}{30}\sum\limits_{i=1}^{30}({E}_{i}-\mu {)}^{2}}$ — Đánh giá độ ổn định/độ tin cậy của thuật toán qua các lần chạy độc lập.  
* Median (Trung vị): Thường dùng bổ sung khi phân phối sai số bị lệch nhiều (skewed distribution).

Quy tắc làm tròn sai số (Zero Threshold):

* Theo đúng giao thức bạn đã nêu, nếu $E(x)<1{0}^{-8}$, giá trị sai số này phải được quy về $0.00E+00$ trong bảng kết quả.

### 2\. Kiểm định thống kê so sánh (Statistical Hypothesis Tests)

Để khẳng định Thuật toán A vượt trội hơn Thuật toán B một cách có ý nghĩa thống kê (không phải do may mắn), bắt buộc phải dùng các phép kiểm định phi tham số (Non-parametric tests):

#### a. Kiểm định Wilcoxon (Wilcoxon Signed-Rank Test)

* So sánh từng cặp: Thuật toán của bạn vs. từng Thuật toán đối chứng trên từng hàm đơn lẻ.  
* Mức ý nghĩa tiêu chuẩn: $\alpha =0.05$.  
* Ký hiệu kết quả (+ / \= / \-):  
  * \+ (Win): Thuật toán đề xuất tốt hơn có ý nghĩa thống kê.  
  * \= (Tie): Hai thuật toán tương đương nhau (không có khác biệt ý nghĩa).  
  * \- (Lose): Thuật toán đề xuất kém hơn có ý nghĩa thống kê.

#### b. Kiểm định Friedman (Friedman Test) & Rank trung bình

* Đánh giá tổng thể hiệu suất trên toàn bộ 29 hàm (CEC2017) hoặc 12 hàm (CEC2022).  
* Tính Mean Rank (Xếp hạng trung bình) cho mỗi thuật toán. Thuật toán có Mean Rank càng nhỏ (gần 1\) thì xếp hạng tổng thể càng cao.

### 3\. Đồ thị và Chỉ số đánh giá tiến trình (Convergence & Speed)

Để đánh giá tốc độ hội tụ theo ngân sách đánh giá hàm (NFE \- Number of Function Evaluations):

* Đường cong hội tụ (Convergence Curves): Đồ thị biểu diễn giá trị $Mean(E)$ theo số lần đánh giá hàm (NFE từ $1$ đến $1{0}^{4}\times D$ hoặc ngân sách CEC2022).  
* Success Rate (Tỷ lệ thành công \- tùy chọn): Tỷ lệ % số lần chạy (trong 30 lần) đạt được $E(x)\leq 1{0}^{-8}$.

4\. Đường hội tụ theo FES (Median Error, Thang Log)  
Trong các cuộc thi CEC hoặc các tạp chí SCI/SCIE uy tín, việc vẽ đường hội tụ dùng Trung vị (Median) thay vì Trung bình (Mean) là bắt buộc.

* Lý do dùng Median: Thuật toán tiến hóa đôi khi có 1-2 lần chạy bị kẹt tệ hại (outlier) làm giá trị Mean bị kéo lệch rất cao, trong khi Median phản ánh chính xác "tiến trình điển hình" của thuật toán.  
* Cách thể hiện trên đồ thị:  
  * Trục X: Số lần đánh giá hàm (FES \- Number of Function Evaluations) hoặc tỷ lệ phần trăm ngân sách đã dùng (\$0\\%\$ đến \$100\\%\$).  
  * Trục Y: Thang logarit của sai số trung vị (${\log }_{10}({E}_{median})$). Thang log giúp biểu diễn sự sụt giảm sai số từ $1{0}^{4}$ xuống $1{0}^{-8}$ một cách rõ ràng.  
  * Đường biểu diễn: Thường vẽ dạng mờ vùng bao (shaded area từ phân vị Q1 đến Q3) hoặc chỉ vẽ các đường Median của từng thuật toán so sánh để dễ nhìn.

### 5\. Đánh giá Chi phí Tính toán 

### a. Thời gian chạy thực tế (CPU Time)

* Đo tổng thời gian bằng giây (seconds) để hoàn thành 30 lần chạy trên cùng một cấu hình máy tính (CPU, RAM) cho một chiều $D$ cụ thể (ví dụ $D=30$).  
* Trình bày trong bảng tổng hợp thời gian chạy so với các thuật toán đối chứng 

### b. Độ phức tạp tính toán theo chuẩn CEC (Time Complexity Analysis)

Theo giao thức CEC, bạn cần tính thời gian thông qua công thức chuẩn:

* ${T}_{0}$: Thời gian chạy 1 vòng lặp cơ bản.  
* ${T}_{1}$: Thời gian chạy hàm chuẩn (ví dụ F1) với $1{0}^{5}$ lần đánh giá.  
* ${T}_{2}$: Thời gian chạy thuật toán của bạn kèm theo hàm F1 trong $1{0}^{5}$ lần đánh giá.  
* Báo cáo chỉ số $\frac{{T}_{2}-{T}_{1}}{{T}_{0}}$ để minh bạch hóa tốc độ thực thi độc lập phần cứng.

