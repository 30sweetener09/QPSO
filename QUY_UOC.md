# Quy ước chung của nhóm (bản nháp v0.2)

Tài liệu này và package `evobench/` là giao diện chung mà mọi thuật toán phải tuân theo. Mục tiêu: 13 thuật toán được chạy và đo theo đúng một cách, để mọi khác biệt trong kết quả đến từ thuật toán chứ không phải từ cách cài đặt.

Mọi mục từng đánh dấu ⚠ (chưa chốt) đã được chốt ngày 08/12/2026; danh sách ở mục 8. Từ nay chỉ sửa file này và [evobench/conventions.py](evobench/conventions.py) khi cả nhóm đồng ý, vì đổi giao thức nghĩa là phải chạy lại kết quả.

## 1. Cài đặt và lệnh thường dùng

Cần Python 3.11 trở lên.

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m pytest                                    # toàn bộ test (241), khoảng 20–50 giây
python -m pytest tests/test_algorithms.py -k qpso   # chỉ test thuật toán qpso
python -m evobench.runner --algo random_search --suite toy --runs 0 1 2     # chạy thử
python -m evobench.runner --algo qpso --suite cec2017 --dims 10 --jobs 8    # chạy thật
python -m evobench.analysis --suite cec2017 --dim 10 --plot-funcs 1 5 10 22  # thống kê, biểu đồ
bash scripts/campaign.sh                            # chiến dịch đầy đủ 13 thuật toán
python -m evobench.status                           # mỗi thuật toán đã có bao nhiêu lần chạy
python scripts/ablation.py --suite cec2017 --dim 10 --runs 30 --jobs 2   # ablation EAD-QPSO
python -m evobench.complexity --suite cec2017       # T0/T1/T2 theo CEC (chạy khi máy rảnh)
```

Các tùy chọn khác của runner:

- `--funcs 1 3 4`: chỉ chạy một số hàm.
- `--param alpha_end=0.4`: ghi đè một siêu tham số.
- `--max-fes 5000`: chỉ để debug; kết quả ghi vào `results_debug/`.
- `--overwrite`: chạy lại cả những lần chạy đã có kết quả.

Runner bỏ qua các lần chạy đã có file kết quả, nên chạy lại cùng lệnh sẽ tiếp tục phần còn dang dở.

## 2. Cấu trúc thư mục

```
evobench/
  conventions.py   hằng số giao thức: miền, ngân sách, số lần chạy, seed, f*
  problem.py       Problem: đếm FES, kiểm tra biên, ghi đường hội tụ
  optimizer.py     lớp cơ sở Optimizer, @register, repair_bounds
  cec.py           CEC2017 và CEC2022 viết lại bằng NumPy từ code C chính thức
  benchmarks.py    get_function(): chọn hàm CEC (bản NumPy) hoặc hàm "toy" để test
  runner.py        chạy thực nghiệm, lưu kết quả JSON
  analysis.py      thống kê (Mean/Std/…, Wilcoxon, Friedman) và biểu đồ
  algorithms/      mỗi thuật toán một file
third_party/       code C và dữ liệu chính thức của CEC2017, CEC2022 (chỉ đọc)
tests/             test tự động; thuật toán mới được test tự động
results/           kết quả, một file JSON cho mỗi lần chạy
results_ablation/  kết quả ablation EAD-QPSO (scripts/ablation.py), EAD-QPSO bản đủ và v2
report/            đầu ra của analysis.py, ablation.py, complexity.py
scripts/           campaign.sh (chiến dịch đầy đủ), ablation.py
```

## 3. Viết một thuật toán

Mỗi thuật toán là một file trong `evobench/algorithms/`. Không cần sửa file nào khác: thuật toán được tìm thấy và test tự động. Ví dụ:

```python
# evobench/algorithms/pso.py
import numpy as np
from evobench import Optimizer, register, repair_bounds
from evobench import conventions as C


@register("pso")
class PSO(Optimizer):
    """PSO quán tính giảm tuyến tính. Nguồn: <bài gốc, mục/bảng tham số>."""

    defaults = {"pop_size": C.PSO_FAMILY_POP_SIZE, "w_start": 0.9, "w_end": 0.4,
                "c1": 2.0, "c2": 2.0}

    def run(self, problem, rng):
        p = self.params
        n, d = p["pop_size"], problem.dim
        X = rng.uniform(problem.lb, problem.ub, (n, d))
        V = np.zeros((n, d))
        P, fP = X.copy(), problem.evaluate(X)              # pbest
        while not problem.exhausted:
            w = p["w_start"] - (p["w_start"] - p["w_end"]) * problem.progress
            g = P[np.argmin(fP)]                            # gbest
            r1, r2 = rng.random((n, d)), rng.random((n, d))
            V = w * V + p["c1"] * r1 * (P - X) + p["c2"] * r2 * (g - X)
            X = repair_bounds(X + V, problem.lb, problem.ub)
            fX = problem.evaluate(X)
            better = fX < fP
            P[better], fP[better] = X[better], fX[better]
```

Ví dụ này chỉ để minh họa giao diện. Nó chưa có giới hạn vận tốc, nên chưa phải bản PSO dùng cho báo cáo.

### Quy tắc bắt buộc

1. **Đăng ký tên** bằng `@register("ten")`, viết chữ thường. Tên này được dùng trong lệnh chạy và làm tên thư mục kết quả.
2. **Mọi siêu tham số nằm trong `defaults`**, với giá trị theo bài gốc. Ghi nguồn (bài báo, mục hoặc bảng tham số) trong docstring. Trong `run()` không được có hằng số tự đặt. Chỉ dùng kiểu Python thuần (int, float, str, bool, list), để tham số ghi được vào file kết quả.
3. **Mọi số ngẫu nhiên lấy từ `rng`** được truyền vào. Không dùng `np.random.*` toàn cục, module `random` hay seed riêng. Thư viện ngoài thì seed bằng `int(rng.integers(2**31))`. Test sẽ kiểm tra: chạy hai lần cùng seed phải ra kết quả giống hệt.
4. **Chỉ đánh giá qua `problem.evaluate`.** Nên đánh giá cả lô `(n, D)` một lần thay vì từng điểm.
5. **Chạy đến khi `problem.exhausted`.** Thuật toán tự dừng sớm (ví dụ CMA-ES hội tụ) thì phải khởi động lại cho đến hết ngân sách. Test sẽ kiểm tra điều này.
6. **Lịch tham số tính theo `problem.progress`** (= FES / MaxFES), không theo số thế hệ: thay `t/T` trong bài báo bằng `problem.progress`. Lý do: số thế hệ phụ thuộc kích thước quần thể, còn ngân sách thì tính bằng FES.
7. **Không đánh giá điểm ngoài miền.** Sửa biên bằng `repair_bounds(X, lb, ub, method)`; các cách sửa có sẵn là `clip`, `reflect`, `random`, `midpoint`. Điểm ngoài miền làm `evaluate` báo lỗi `OutOfBoundsError`.
8. **Không bắt `BudgetExhausted`** và không đọc thuộc tính bắt đầu bằng `_` của `Problem`. Giá trị tối ưu `f*` nằm ở đó, và thuật toán không được biết.
9. **`run()` không cần trả về gì.** `Problem` tự ghi nghiệm tốt nhất và đường hội tụ.

### Những gì thuật toán được dùng từ `Problem`

| Thuộc tính / hàm | Ý nghĩa |
|---|---|
| `dim`, `lb`, `ub` | số chiều; mảng cận dưới và cận trên (chỉ đọc) |
| `max_fes`, `fes`, `remaining` | ngân sách, số lần đã đánh giá, số lần còn lại |
| `progress` | `fes / max_fes`, trong khoảng [0, 1] |
| `exhausted` | `True` khi phải dừng: hết ngân sách, hoặc đã đạt E < 10⁻⁸ |
| `evaluate(X)` | `X` shape `(D,)` thì trả về float; shape `(n, D)` thì trả về mảng `(n,)`. Nếu lô vượt ngân sách còn lại, các điểm thừa nhận giá trị `inf` |

### Viết một biến thể QPSO

QPSO gốc nằm ở [evobench/algorithms/qpso.py](evobench/algorithms/qpso.py), và đồng thời là lớp dùng chung cho cả họ QPSO. Mỗi vòng lặp được tách thành các bước nhỏ. Biến thể kế thừa `QPSO`, đăng ký tên mới, và **chỉ ghi đè bước mình thay đổi**. Nhờ vậy, mọi phần còn lại (khởi tạo, cập nhật pbest/gbest, xử lý biên) giống hệt QPSO gốc.

| Bước | Mặc định | Ví dụ biến thể ghi đè |
|---|---|---|
| `mbest(swarm, rng)` | C = trung bình các pbest | Type 2-II: pbest của một hạt ngẫu nhiên |
| `alpha(swarm, problem)` | giảm tuyến tính 1.0 → 0.5 theo FES | Adaptive QPSO |
| `attractor(swarm, rng)` | p = φ·P + (1−φ)·G | GQPSO: điểm hút phân phối Gauss |
| `sample(swarm, p, alpha, rng)` | X = p ± α·\|X − C\|·ln(1/u) | Type 1: dùng \|X − p\| thay cho \|X − C\| |
| `after_update(swarm, problem, rng)` | không làm gì | di cư, đột biến, tinh chỉnh (ví dụ `dm_qpso`: di cư theo Gong et al. 2024; `ed_qpso`: bước DE) |
| `repair(...)` | clip | không đổi: cả họ dùng chung |

Ví dụ: GQPSO chỉ cần đổi điểm hút (Sun et al. 2011, Eq. 15).

```python
# evobench/algorithms/gqpso.py
import numpy as np
from evobench import register
from evobench.algorithms.qpso import QPSO


@register("gqpso")
class GQPSO(QPSO):
    def attractor(self, swarm, rng):
        p = super().attractor(swarm, rng)
        return rng.normal(p, np.abs(swarm.C - swarm.P))
```

Trong các bước, `swarm` chứa toàn bộ trạng thái của bầy:
- `X`, `fX`: vị trí hiện tại và giá trị hàm tại đó.
- `P`, `fP`: pbest và giá trị hàm tại pbest.
- `g`, `G`, `fG`: chỉ số hạt giữ gbest, gbest và giá trị hàm tại gbest.
- `C`: mbest của vòng hiện tại.
- `improved`: hạt nào vừa cải thiện pbest.
- `iteration`: số vòng lặp đã xong.

Trạng thái riêng của biến thể (ví dụ lịch sử α) cũng lưu vào `swarm`, không lưu vào `self`.

Lớp này khác Algorithm 1 trong bài báo ở một điểm: **cập nhật đồng bộ**. Cả bầy được đánh giá trong một lô, rồi mới sinh vị trí mới; bài báo cập nhật gbest ngay sau từng hạt. Cả họ QPSO dùng chung lớp này, nên so sánh giữa chúng vẫn công bằng. Docstring của file ghi đủ các điểm khác và nguồn của từng công thức.

### Dùng thư viện có sẵn

Hai ví dụ dưới đây đã được chạy thử qua khung với các phiên bản trong `requirements.txt` (mealpy 3.0.2, cma 4.6.0).

**mealpy (ví dụ GWO).** Đặt `epoch` theo ngân sách, vì GWO trong mealpy giảm hệ số `a` theo `epoch / self.epoch`. Đặt sai thì `a` không giảm từ 2 về 0 trong ngân sách. Khung tự dừng mealpy khi hết FES.

```python
def run(self, problem, rng):
    from mealpy import FloatVar, GWO
    n = self.params["pop_size"]
    model = GWO.OriginalGWO(epoch=-(-problem.max_fes // n), pop_size=n)   # ⌈MaxFES / N⌉
    model.solve({"obj_func": problem.evaluate,
                 "bounds": FloatVar(lb=problem.lb.tolist(), ub=problem.ub.tolist()),
                 "minmax": "min", "log_to": None},
                seed=int(rng.integers(2**31)))
```

mealpy có `CL_PSO` nhưng **không có DMS-PSO** (đã kiểm tra cả 3.0.2 và 3.0.3), nên DMS-PSO phải tự cài theo bài gốc.

**cma (CMA-ES).** Tùy chọn `bounds` giữ các điểm trong miền. Vòng ngoài khởi động lại khi cma tự dừng.

```python
def run(self, problem, rng):
    import cma
    while not problem.exhausted:
        es = cma.CMAEvolutionStrategy(
            rng.uniform(problem.lb, problem.ub), self.params["sigma0"],
            {"bounds": [problem.lb.tolist(), problem.ub.tolist()],
             "seed": int(rng.integers(1, 2**31)), "verbose": -9})
        while not es.stop() and not problem.exhausted:
            X = np.array(es.ask())
            f = problem.evaluate(X)
            if problem.exhausted:
                break
            es.tell(list(X), f.tolist())
```

Ví dụ này khởi động lại với cùng kích thước quần thể. Bản `cmaes` của nhóm dùng IPOP-CMA-ES (nhân đôi kích thước quần thể sau mỗi lần khởi động lại, qua tùy chọn `popsize`); đã chốt 08/12/2026.

## 4. Giao thức thực nghiệm

Tất cả đã được cài trong [evobench/conventions.py](evobench/conventions.py). Thuật toán không cần tự xử lý những thứ này.

| | CEC2017 | CEC2022 |
|---|---|---|
| Hàm | 29 hàm: F1, F3–F30 (bỏ F2) | 12 hàm: F1–F12 |
| D | 10, 30, 50, 100 | 10, 20 |
| MaxFES | 10⁴ × D | 2×10⁵ (D=10), 10⁶ (D=20) |
| Số lần chạy | 30 | 30 |
| Miền | [−100, 100]^D | [−100, 100]^D |

- **Sai số** E = f(x) − f\*. Mọi E < 10⁻⁸ được báo cáo là 0.
- **Dừng sớm (chốt 08/12/2026):** một lần chạy dừng ngay khi E < 10⁻⁸ (`STOP_AT_TARGET = True`). Gong et al. 2024 cũng dừng như vậy (mục 4.2.2 của bài). Cách này tiết kiệm thời gian chạy và không làm đổi thống kê, vì mọi E < 10⁻⁸ đều được tính là 0. FES lúc đạt ngưỡng được ghi vào trường `fes_to_target`.
- **Seed:** lần chạy thứ i (0–29) dùng cùng một seed cho mọi thuật toán. Seed chỉ phụ thuộc bộ hàm, hàm, D và i. Kiểm định Wilcoxon signed-rank ghép cặp theo i.
- **Đường hội tụ:** sai số tốt nhất được ghi tại 0.1%, 0.2%, 0.5%, rồi 1%, 2%, …, 100% ngân sách.

## 5. Tham số từng thuật toán

Người cài mỗi thuật toán điền nguồn vào docstring và cập nhật bảng này. Cột "Xử lý biên" là cách gọi `repair_bounds`.

| Thuật toán (tên trong `--algo`) | Kích thước quần thể N | Xử lý biên | Tham số chính |
|---|---|---|---|
| QPSO (`qpso`) | `PSO_FAMILY_POP_SIZE` = 40 | clip | Type 2-I (có mbest); α giảm tuyến tính 1.0 → 0.5 theo `progress` (Sun et al. 2012, mục 4.3, Bảng 2) |
| Adaptive QPSO (`aqpso`) | 40 | clip | QPSO hướng đa dạng (ý tưởng của Sun, Xu & Fang 2006, SEAL): d_low 1e-3, d_high 0.05, α khi "nổ" 2.0, 10% ngân sách cuối về lịch tuyến tính. Nhóm không có bài gốc trong tay nên ngưỡng do nhóm tự đặt; chốt giữ nguyên ngày 08/12/2026. Báo cáo phải nói rõ hai điều: ngưỡng tự đặt, và ở CEC2017 D=10 (30 lần chạy) cơ chế nổ không kích hoạt ở 55% số lần chạy (476/870; khi đó kết quả trùng hệt QPSO) |
| GQPSO (`gqpso`) | 40 | clip | Điểm hút p ~ N(p, \|C − P_i\|) (Sun et al. 2011, Eq. 15); α như QPSO |
| DM-QPSO (`dm_qpso`, thuật toán thứ 13) | 40 | clip | Gong et al. 2024 (FGCS 157), Algorithm 2: QPSO gốc + di cư theo khoảng cách Hamming trung bình của pbest (Eq. 18). Mỗi vòng: nếu số giá trị khác nhau của mean_H ≤ 2 thì vị trí hạt tệ nhất := vị trí hạt tốt nhất, ngược lại vị trí hạt có mean_H nhỏ nhất := vị trí hạt tốt nhất. Cách hiểu những chỗ bài không nói rõ: xem docstring `dm_qpso.py` |
| **ED-QPSO** (`ed_qpso`, **thuật toán đề xuất**, chốt 08/12/2026) | 40 | clip | QPSO gốc + (E) điểm hút ưu tú: gbest thay bằng một pbest ngẫu nhiên trong 20% tốt nhất + (D) tinh chỉnh pbest kiểu DE (F = 0.5, CR = 0.9) cho các hạt không cải thiện; α giảm tuyến tính 1.0 → 0.5 như QPSO. Là EAD-QPSO bỏ (A), trùng từng bit với cấu hình ablation EAD-A. Ablation (30 lần chạy, Wilcoxon, + / = / −): CEC2017 D=10 so với EAD bản đủ 9/20/0, so với QPSO 18/11/0; CEC2022 D=10 so với EAD bản đủ 3/8/1, so với QPSO 3/9/0. Bỏ E hoặc bỏ D đều kém hẳn ở cả hai bộ. Xem `report/ablation_*.md`, `report/ead_variants.md` |
| EAD-QPSO (`ead_qpso`, chỉ dùng cho ablation) | 40 | clip | ED-QPSO + (A) α riêng từng hạt lấy mẫu N(μ, 0.1) từ bộ nhớ thành công H = 5, μ khởi đầu 0.75, kẹp [0.3, 1.2]. Ba cờ `elite_attractor`, `adaptive_alpha`, `de_refine` dùng cho ablation. Không chọn vì (A) gây hại; kết quả nằm trong `results_ablation/EAD/` |
| EAD-QPSO v2 (`ead_qpso_v2`, không chọn) | 40 | clip | Như EAD-QPSO, chỉ khác: ô nhớ α là trung bình Lehmer có trọng số Σw·α²/Σw·α. Kém ED-QPSO trên CEC2017 D=10 (hơn 1, tương đương 23, kém 5 hàm) và phức tạp hơn; kết quả nằm trong `results_ablation/ead_qpso_v2/` |
| PSO (`pso`) | 40 | clip, vận tốc chiều bị kẹp về 0 | LDW-PSO: w 0.9 → 0.4 theo `progress`; c1 = c2 = 2.0; vmax = 0.5·(ub − lb) |
| CLPSO (`clpso`) | 10 nếu D ≤ 10, ngược lại 40 (Liang et al. 2006) | hạt ngoài miền không được đánh giá | Pc_i từ 0.05 đến 0.5; khoảng làm tươi m = 7; w 0.9 → 0.4; c = 1.49445; vmax = 0.2·(ub − lb) |
| DMS-PSO (`dms_pso`) | 10 bầy con × 3 hạt (Liang & Suganthan 2005) | clip | Tái nhóm mỗi R = 5 thế hệ; w = 0.729; c1 = c2 = 1.49445; vmax 0.2; 10% ngân sách cuối chạy như một bầy toàn cục |
| GWO (`gwo`) | 30 | clip | a giảm 2 → 0 theo `progress`; α, β, δ là 3 nghiệm tốt nhất từng gặp |
| GA (`ga`) | 100 | clip | Tournament 2; SBX (ηc = 20, pc = 0.9); đột biến đa thức (ηm = 20, pm = 1/D); giữ 1 cá thể ưu tú |
| DE (`de`) | 100 | clip | DE/rand/1/bin; F = 0.5, CR = 0.9 |
| L-SHADE (`lshade`) | 18·D, giảm tuyến tính theo FES về 4 | midpoint (như bài gốc) | H = 6; |A| = 2.6·N; p = 0.11; theo Tanabe & Fukunaga (2014) |
| CMA-ES (`cmaes`) | 4 + ⌊3 ln D⌋, nhân 2 mỗi lần khởi động lại (IPOP) | tùy chọn `bounds` của cma | σ0 = 50; khởi động lại khi cma tự dừng |

Họ QPSO và PSO **bắt buộc dùng chung N và cùng cách xử lý biên**. Như vậy, khi thuật toán đề xuất thắng QPSO, chiến thắng đến từ cơ chế mới chứ không phải từ khác biệt cài đặt. Nên viết QPSO gốc thành một lớp dùng chung; các biến thể kế thừa lớp này và chỉ thay phần khác biệt.

## 6. Định dạng kết quả

Mỗi lần chạy tạo một file `results/<suite>/D<dim>/<algo>/F<fid>_run<run>.json`, ví dụ `results/cec2017/D10/qpso/F03_run07.json`.

| Trường | Ý nghĩa |
|---|---|
| `algo`, `params` | tên thuật toán và đủ bộ siêu tham số đã dùng |
| `suite`, `fid`, `dim`, `run`, `seed` | lần chạy nào |
| `max_fes`, `fes_used`, `budget_ok` | ngân sách và số FES đã dùng; `budget_ok = false` nghĩa là thuật toán dừng sớm, tức có lỗi |
| `final_error` | sai số tốt nhất, chưa làm tròn |
| `fes_to_target` | FES lúc lần đầu đạt E < 10⁻⁸, hoặc `null` nếu không đạt |
| `checkpoints_fes`, `curve_error` | đường hội tụ: các mốc FES và sai số tốt nhất tại mỗi mốc |
| `cpu_time_s`, `wall_time_s` | thời gian CPU và thời gian thực của cả lần chạy |
| `platform`, `cpu`, `python`, `numpy`, `finished_at` | máy và môi trường đã chạy |

**Khi viết script thống kê:**

- Chỉ dùng file có `max_fes == conventions.max_fes(suite, dim)` và `budget_ok == true`.
- Gọi `conventions.clean_error()` trước mọi phép thống kê và kiểm định. Nếu không, hai thuật toán cùng đạt tối ưu với sai số 10⁻⁹ và 10⁻¹² sẽ bị coi là khác nhau.
- Std dùng công thức chia cho 30: `np.std(x)` (mặc định `ddof=0`). Không dùng `pandas.Series.std()`, vì hàm này mặc định chia cho 29.
- Trên thang log, sai số 0 không vẽ được: dùng `max(E, 1e-8)` khi vẽ.
- Kiểm định Wilcoxon signed-rank ghép cặp theo trường `run`.

## 7. Thời gian chạy

`evobench` đặt mỗi tiến trình chạy một luồng (`OMP_NUM_THREADS=1`). Như vậy thời gian CPU so sánh được giữa các thuật toán, và nhiều tiến trình chạy song song không tranh luồng của nhau. Nên đặt `--jobs` bằng số nhân vật lý của máy. Bảng so sánh thời gian chạy trong báo cáo phải đo trên cùng một máy.

Bản NumPy (`evobench/cec.py`) đánh giá cả lô: khoảng 0.3–13 µs mỗi điểm với CEC2017 D=30 và 0.3–16 µs với CEC2022 D=20 (lô 100 điểm), tức nhanh hơn opfunu (77–483 µs) hàng chục đến hàng trăm lần. Bây giờ thời gian chủ yếu nằm ở chính thuật toán. Một lần chạy CEC2017 D=10 (10⁵ FES) mất 0.2–14 giây tùy thuật toán; CMA-ES (thư viện cma) và CLPSO (quần thể nhỏ, nhiều vòng lặp Python) chậm nhất.

## 8. Quyết định đã chốt và việc còn mở

1. **Đã giải quyết: chọn bản cài đặt CEC.** opfunu 1.0.4 không khớp code C chính thức, nên nhóm chuyển sang bản NumPy tự viết lại từ code C (`evobench/cec.py`). Kết quả chạy bằng opfunu không dùng được cho báo cáo; mỗi file kết quả mới có trường `benchmark` = `evobench.cec/1`, và `analysis.py` bỏ qua mọi file không có trường này.
   - Lỗi của opfunu đã xác minh (so với code C, trên cùng điểm x):
     - CEC2017 bị đánh số lại (bỏ F2), và nạp file dữ liệu theo số của chính nó, tức dùng dịch chuyển/xoay của hàm chính thức liền trước (đã xác nhận ở F4, F5: khớp đến 1e-15 khi dùng dữ liệu của hàm liền trước).
     - Nhiều công thức sai ở cả hai bộ: Rastrigin thiếu hệ số co giãn 5.12/100; Zakharov thiếu trọng số i; Schaffer F7, Lunacek bi-Rastrigin, Levy và Non-continuous Rastrigin khác bản C; trong hàm lai, Schwefel thiếu hệ số 1000/100.
   - Bản NumPy đã kiểm tra:
     - f(x\*) = f\* cho đủ 29 hàm CEC2017 × 4 D và 12 hàm CEC2022 × 2 D (sai lệch lớn nhất 7e-12).
     - 54/54 file dữ liệu CEC2022 của opfunu trùng bản chính thức; khi cho cùng dữ liệu, bản NumPy khớp opfunu đến 1e-15 ở các hàm opfunu cài đúng (CEC2017 F1, F4, F10; CEC2022 F2).
     - Phần khung hàm lai (hoán vị, chia nhóm `ceil(p·D)`) và hàm tổng hợp (trọng số `cf_cal`) khớp opfunu đến 1e-16 sau khi bắt chước đúng các lỗi công thức đã biết của opfunu.
     - 16 hàm cơ sở, tách riêng khỏi phép dịch/xoay: 15 hàm khớp cài đặt độc lập trong `opfunu.utils.operator` đến 1e-10 (sau khi khử hệ số co giãn của bản C); Schaffer F7 khớp công thức trong code C (bản opfunu sai hàm này). Riêng Lunacek bi-Rastrigin và Zakharov chỉ được kiểm tra bằng cách đọc lại code C.
     - Bản NumPy giữ nguyên các "lỗi" của code C chính thức (xem docstring `cec.py`): Schaffer F7 đọc vectơ chưa xoay; bước làm tròn của Non-continuous Rastrigin mất tác dụng; Levy của CEC2017 có tối ưu tại o + M⁻¹·1 chứ không tại o.
   - **Đã đối chiếu cả hai bộ với code C gốc khi chạy thật (08/12/2026).** CEC2017: DLL build từ code C chính thức (`python -m evobench.build_native`) cho cùng kết quả với bản NumPy ở cả 29 hàm × D = 10/30/50/100, trên 151 điểm mỗi trường hợp (100 điểm ngẫu nhiên, 50 điểm gần tối ưu, x\*). Sai lệch lớn nhất 1e-10, ở F10 D=100 tại x\*, nơi chính code C cũng cho E(x\*) = 1.1e-10 (sai số làm tròn số thực trong Schwefel); F10 D=50 tương tự (1.5e-11); mọi ô còn lại ≤ 8.5e-14. Tất cả nhỏ hơn nhiều ngưỡng 1e-8. Code C cũng xác nhận x\* của bản NumPy, kể cả F9 (o + M⁻¹·1). Chạy lại: `python scripts/verify_cec_dll.py --suite cec2017`; bảng ở `report/verify_cec2017_dll.md`.
     CEC2022: DLL build từ `cec22_test_func.cpp` chính thức cho cùng kết quả với bản NumPy ở cả 12 hàm × D = 10/20, cùng cách lấy điểm; sai lệch lớn nhất 4.1e-14. Mọi x\* đều nằm trong miền và cho E = 0 theo code C, kể cả F9 của CEC2022: sai số ≈ 229 mà mọi thuật toán gặp ở hàm này là tính chất của bộ hàm, không phải lỗi cài đặt. Chạy lại: `python scripts/verify_cec_dll.py --suite cec2022`; bảng ở `report/verify_cec2022_dll.md`.
2. **Đã chốt (08/12/2026):** dừng sớm khi E < 10⁻⁸ (`STOP_AT_TARGET = True`); `PSO_FAMILY_POP_SIZE = 40`; N của GA = 100, DE = 100, GWO = 30; CMA-ES dùng IPOP, σ0 = 50. Giữ nguyên bản nháp, vì đều là giá trị thông dụng trong tài liệu, và đổi bây giờ sẽ phải chạy lại phần chiến dịch đã xong. Nếu nhóm vẫn muốn đổi một giá trị, chỉ cần chạy lại các thuật toán bị ảnh hưởng: runner tự từ chối kết quả cũ có tham số khác.
3. **Đã chốt (08/12/2026):**
   - Thuật toán đề xuất là **ED-QPSO** (`ed_qpso`) = EAD-QPSO bỏ α thích nghi (mục 5).
   - Thuật toán thứ 13 là **DM-QPSO** (`dm_qpso`, Gong et al. 2024), cài theo Algorithm 2 của bài. Đây là tài liệu [2] trong slide đề xuất và là biến thể QPSO mới nhất trong danh sách.
   - Adaptive QPSO giữ bản hướng đa dạng hiện tại (mục 5), vì nhóm không có bài gốc cụ thể. Có thể thay sau: chỉ cần chạy lại riêng `aqpso`.
4. **Còn mở:** độ phức tạp tính toán theo quy định CEC (T0, T1, T2) chưa đo. Chạy `python -m evobench.complexity --suite cec2017` (mặc định đo 13 thuật toán của chiến dịch) trên một máy rảnh.
5. **Còn mở:** chia việc chạy CEC2017 D=50 và D=100 cho máy của các thành viên (xem BAO_CAO_TIEN_DO.md mục 6).
