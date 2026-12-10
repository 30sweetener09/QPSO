"""Hàm benchmark.

get_function(suite, fid, dim) trả về một đối tượng gọi được với mảng (n, dim)
và trả về mảng (n,) giá trị f, kèm các thuộc tính dim, lb, ub, f_opt.

- "cec2017", "cec2022": bản NumPy viết lại từ code C chính thức (evobench/cec.py), đọc
  dữ liệu chính thức trong third_party/. Đánh giá cả lô, nhanh hơn opfunu hàng trăm lần.
  Mọi chỉ số hàm là chỉ số CHÍNH THỨC của CEC.
- get_function(..., backend="opfunu"): bản opfunu, CHỈ giữ lại để đối chiếu.
  ⚠ opfunu 1.0.4 KHÔNG khớp code C chính thức (QUY_UOC.md mục 8): CEC2017 bị đánh số lại
  và nạp nhầm dữ liệu của hàm liền trước; nhiều hàm của cả hai bộ sai công thức (thiếu hệ
  số co giãn, Zakharov thiếu trọng số i, Schaffer F7 / Lunacek / Levy / Non-continuous
  Rastrigin khác bản C). Không dùng opfunu cho kết quả báo cáo.
- "toy": hai hàm đơn giản, không cần dữ liệu ngoài; chỉ dùng để test.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from . import conventions as C


class BenchmarkFunction(Protocol):
    dim: int
    lb: float
    ub: float
    f_opt: float

    def __call__(self, X: np.ndarray) -> np.ndarray: ...


# Tên chính thức của từng hàm (theo tài liệu kỹ thuật CEC), dùng để kiểm tra rằng
# chỉ số chính thức được đổi sang đúng lớp của opfunu.
_OFFICIAL_NAMES = {
    "cec2017": {
        1: "Bent Cigar", 3: "Zakharov", 4: "Rosenbrock", 5: "Rotated Rastrigin",
        6: "Schaffer", 7: "Lunacek", 8: "Non-Continuous Rastrigin", 9: "Levy", 10: "Schwefel",
        **{k: f"Hybrid Function {k - 10}" for k in range(11, 21)},
        **{k: f"Composition Function {k - 20}" for k in range(21, 31)},
    },
    "cec2022": {
        1: "Zakharov", 2: "Rosenbrock", 3: "Schaffer", 4: "Non-Continuous Rastrigin", 5: "Levy",
        **{k: f"Hybrid Function {k - 5}" for k in range(6, 9)},
        **{k: f"Composition Function {k - 8}" for k in range(9, 13)},
    },
}


def _opfunu_index(suite: str, fid: int) -> int:
    """Chỉ số chính thức -> chỉ số lớp trong opfunu (opfunu bỏ CEC2017 F2 và đánh số lại)."""
    if suite == "cec2017" and fid >= 3:
        return fid - 1
    return fid


class _OpfunuFunction:
    def __init__(self, suite: str, fid: int, dim: int):
        try:
            from opfunu.cec_based import cec2017, cec2022
        except ImportError as exc:
            raise ImportError("cần cài opfunu: pip install -r requirements.txt") from exc
        module = {"cec2017": cec2017, "cec2022": cec2022}[suite]
        idx = _opfunu_index(suite, fid)
        self._f = getattr(module, f"F{idx}{suite[3:]}")(ndim=dim)
        self.dim = dim
        self.lb, self.ub = C.LOWER_BOUND, C.UPPER_BOUND

        name = type(self._f).name.split(": ", 1)[1]
        expected = _OFFICIAL_NAMES[suite][fid]
        matches = (name.endswith(expected) if expected.startswith(("Hybrid", "Composition"))
                   else expected in name)
        if not matches:
            raise RuntimeError(f"{suite} F{fid} phải là '{expected}', opfunu F{idx} là '{name}'")

        # Sai số E = f - f* chỉ đúng khi f* là giá trị tối ưu của chính hàm đã cài.
        # opfunu đặt độ lệch CEC2017 theo số của nó (100 * idx), khác số chính thức
        # (100 * fid); E không đổi vì cả f lẫn f* cùng lệch như nhau.
        self.f_opt = float(self._f.f_global)
        expected_bias = 100.0 * idx if suite == "cec2017" else C.F_OPT[suite][fid]
        if self.f_opt != expected_bias:
            raise RuntimeError(f"opfunu {suite} F{idx}: f* = {self.f_opt}, cần {expected_bias}")
        if np.any(self._f.lb != self.lb) or np.any(self._f.ub != self.ub):
            raise RuntimeError(f"opfunu {suite} F{fid}: miền tìm kiếm khác [-100, 100]")

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._f.evaluate(x) for x in X], dtype=float)

    @property
    def x_opt(self) -> np.ndarray:
        """Nghiệm tối ưu (chỉ dùng để test, thuật toán không được biết)."""
        return np.asarray(self._f.x_global, dtype=float)


class _OfficialCEC:
    """Code C++ chính thức của ban tổ chức (third_party/<bộ hàm>), gọi qua ctypes.

    CHỈ để đối chiếu bản NumPy với code C gốc (scripts/verify_cec_dll.py); không nối vào
    get_function. Cần build DLL một lần: python -m evobench.build_native. Đã đối chiếu ngày
    08/12/2026: khớp bản NumPy ở mọi hàm, mọi D của cả hai bộ (report/verify_*_dll.md).
    Không có x_opt: dùng CECFunction.x_opt (F9 của CEC2017 có tối ưu o + M⁻¹·1, không phải o).
    """

    suite = ""
    _entry = ""
    _lib = None

    @classmethod
    def _load(cls):
        if cls._lib is None:
            import ctypes

            from .build_native import NATIVE, dll_path
            path = dll_path(cls.suite)
            if not path.exists():
                raise FileNotFoundError(f"chưa có {path}; chạy: python -m evobench.build_native")
            lib = ctypes.CDLL(str(path))
            dbl_p = ctypes.POINTER(ctypes.c_double)
            entry = getattr(lib, cls._entry)
            entry.argtypes = [dbl_p, dbl_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            entry.restype = None
            lib.set_data_dir.argtypes = [ctypes.c_char_p]
            lib.set_data_dir(str(NATIVE[cls.suite][0] / "input_data").encode())
            cls._lib, cls._dbl_p, cls._eval = lib, dbl_p, entry
        return cls._lib

    def __init__(self, fid: int, dim: int):
        self._load()
        self.fid, self.dim = fid, dim
        self.lb, self.ub = C.LOWER_BOUND, C.UPPER_BOUND
        self.f_opt = C.F_OPT[self.suite][fid]

    def __call__(self, X: np.ndarray) -> np.ndarray:
        # Bản sao C-order: code C đọc x[i*nx + j] và không được phép sửa mảng của thuật toán.
        X = np.array(X, dtype=np.float64, order="C", copy=True)
        f = np.empty(len(X), dtype=np.float64)
        self._eval(X.ctypes.data_as(self._dbl_p), f.ctypes.data_as(self._dbl_p),
                   self.dim, len(X), self.fid)
        return f


class _OfficialCEC2017(_OfficialCEC):
    suite, _entry = "cec2017", "cec17_eval"


class _OfficialCEC2022(_OfficialCEC):
    suite, _entry = "cec2022", "cec22_eval"


OFFICIAL = {"cec2017": _OfficialCEC2017, "cec2022": _OfficialCEC2022}


class _ToyFunction:
    """F1: sphere dịch chuyển. F2: Rastrigin dịch chuyển. f* = 100·fid giống kiểu CEC."""

    def __init__(self, fid: int, dim: int):
        self.fid, self.dim = fid, dim
        self.lb, self.ub = C.LOWER_BOUND, C.UPPER_BOUND
        self.f_opt = C.F_OPT["toy"][fid]
        self.x_opt = np.random.default_rng(1000 + dim).uniform(-80, 80, dim)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        Z = X - self.x_opt
        if self.fid == 1:
            f = np.sum(Z ** 2, axis=1)
        else:
            f = np.sum(Z ** 2 - 10 * np.cos(2 * np.pi * Z) + 10, axis=1)
        return f + self.f_opt


BACKENDS = ("numpy", "opfunu")

# Ghi vào mỗi file kết quả. Đổi giá trị này khi sửa công thức hoặc dữ liệu trong cec.py,
# để kết quả cũ không bị trộn với kết quả mới (runner từ chối, analysis bỏ qua).
BENCHMARK_IMPL = "evobench.cec/1"


def get_function(suite: str, fid: int, dim: int, backend: str = "numpy") -> BenchmarkFunction:
    C.validate(suite, fid, dim)
    if suite == "toy":
        return _ToyFunction(fid, dim)
    if backend == "numpy":
        from .cec import CECFunction
        return CECFunction(suite, fid, dim)
    if backend == "opfunu":
        return _OpfunuFunction(suite, fid, dim)
    raise ValueError(f"backend phải là một trong {BACKENDS}")
