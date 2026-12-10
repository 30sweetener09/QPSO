"""Hằng số của giao thức thực nghiệm.

Mọi thành viên import từ đây, không tự gõ lại các con số này trong code của mình.
Đổi bất kỳ giá trị nào ở đây là đổi giao thức: phải báo cả nhóm và chạy lại
toàn bộ kết quả bị ảnh hưởng.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --- Miền tìm kiếm -----------------------------------------------------------
LOWER_BOUND = -100.0
UPPER_BOUND = 100.0

# --- Số lần chạy và ngưỡng sai số ------------------------------------------
N_RUNS = 30
ERROR_ZERO_THRESHOLD = 1e-8  # sai số E < 1e-8 được báo cáo là 0

# Dừng một lần chạy ngay khi E < 1e-8 (tiết kiệm thời gian chạy; không đổi
# thống kê vì mọi E < 1e-8 đều được báo cáo là 0). Đã chốt 08/12/2026.
STOP_AT_TARGET = True

# --- Seed ------------------------------------------------------------------
# Seed của lần chạy thứ i chỉ phụ thuộc (bộ hàm, hàm, D, i), KHÔNG phụ thuộc
# thuật toán. Lần chạy i của mọi thuật toán dùng cùng seed, nên kiểm định
# Wilcoxon signed-rank ghép cặp theo i.
BASE_SEED = 20261208
_SUITE_IDS = {"cec2017": 2017, "cec2022": 2022, "toy": 0}

# --- Kích thước quần thể dùng chung -----------------------------------------
# Họ QPSO (QPSO, Adaptive QPSO, GQPSO, DM-QPSO, thuật toán đề xuất) và PSO chuẩn
# bắt buộc dùng cùng kích thước bầy, để khác biệt kết quả chỉ đến từ cơ chế cập
# nhật. Đã chốt 08/12/2026: 40, đúng giá trị Gong et al. 2024 chọn qua phân tích độ
# nhạy (mục 4.2.1 của bài).
PSO_FAMILY_POP_SIZE = 40

# --- 13 thuật toán của chiến dịch chính --------------------------------------
# Danh sách ALGOS trong scripts/campaign.sh phải giống hệt. ed_qpso là thuật toán đề
# xuất. ead_qpso, ead_qpso_v2 chỉ dùng cho ablation, random_search chỉ là mẫu.
MAIN_ALGOS = ("qpso", "pso", "ga", "de", "clpso", "dms_pso", "gwo", "lshade", "cmaes",
              "aqpso", "gqpso", "dm_qpso", "ed_qpso")
PROPOSED_ALGO = "ed_qpso"

# --- Điểm ghi đường hội tụ ----------------------------------------------------
# Tỷ lệ ngân sách FES tại đó ghi lại sai số tốt nhất đến thời điểm đó:
# 0.1%, 0.2%, 0.5%, rồi 1%, 2%, ..., 100%.
CHECKPOINT_FRACTIONS = (0.001, 0.002, 0.005) + tuple(k / 100 for k in range(1, 101))


@dataclass(frozen=True)
class SuiteSpec:
    funcs: tuple[int, ...]
    dims: tuple[int, ...]


SUITES = {
    # CEC2017: bỏ F2 (ban tổ chức đã loại vì không ổn định).
    "cec2017": SuiteSpec(funcs=(1, *range(3, 31)), dims=(10, 30, 50, 100)),
    "cec2022": SuiteSpec(funcs=tuple(range(1, 13)), dims=(10, 20)),
    # "toy": hàm đơn giản để test khung và thuật toán, không dùng trong báo cáo.
    "toy": SuiteSpec(funcs=(1, 2), dims=(2, 10, 30)),
}

# Giá trị tối ưu f* của từng hàm (theo tài liệu kỹ thuật của CEC).
F_OPT = {
    "cec2017": {i: 100.0 * i for i in range(1, 31)},
    "cec2022": {1: 300.0, 2: 400.0, 3: 600.0, 4: 800.0, 5: 900.0, 6: 1800.0,
                7: 2000.0, 8: 2200.0, 9: 2300.0, 10: 2400.0, 11: 2600.0, 12: 2700.0},
    "toy": {1: 100.0, 2: 200.0},
}


def validate(suite: str, fid: int, dim: int) -> None:
    """Báo lỗi nếu (bộ hàm, hàm, D) không thuộc giao thức."""
    if suite not in SUITES:
        raise ValueError(f"bộ hàm '{suite}' không tồn tại; chọn một trong {sorted(SUITES)}")
    spec = SUITES[suite]
    if fid not in spec.funcs:
        raise ValueError(f"{suite} không có hàm F{fid} trong giao thức; các hàm: {spec.funcs}")
    if dim not in spec.dims:
        raise ValueError(f"{suite} không dùng D={dim}; các giá trị D: {spec.dims}")


def max_fes(suite: str, dim: int) -> int:
    """Ngân sách số lần đánh giá hàm (MaxFES) theo giao thức."""
    if suite not in SUITES or dim not in SUITES[suite].dims:
        raise ValueError(f"không có ngân sách cho {suite}, D={dim}")
    if suite == "cec2017":
        return 10_000 * dim
    if suite == "cec2022":
        return 200_000 if dim == 10 else 1_000_000
    return 1_000 * dim  # toy


def run_seed(suite: str, fid: int, dim: int, run: int) -> int:
    """Seed của lần chạy thứ `run` (0..29). Giống nhau cho mọi thuật toán."""
    seq = np.random.SeedSequence([BASE_SEED, _SUITE_IDS[suite], fid, dim, run])
    return int(seq.generate_state(1)[0])


def checkpoints(budget: int) -> np.ndarray:
    """Các mốc FES (số nguyên, tăng dần) để ghi đường hội tụ."""
    marks = np.round(np.asarray(CHECKPOINT_FRACTIONS) * budget).astype(np.int64)
    return np.unique(np.clip(marks, 1, budget))


def clean_error(errors):
    """Áp quy tắc làm tròn: E < 1e-8 thành 0. Gọi hàm này trước MỌI phép thống kê."""
    e = np.asarray(errors, dtype=float)
    return np.where(e < ERROR_ZERO_THRESHOLD, 0.0, e)
