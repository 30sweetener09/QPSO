"""Problem: lớp bọc hàm benchmark mà MỌI thuật toán phải dùng để đánh giá nghiệm.

Problem là nơi duy nhất đếm FES, kiểm tra biên, ghi sai số tốt nhất và
đường hội tụ. Nhờ vậy kết quả không phụ thuộc vào việc từng thuật toán tự
báo cáo đúng hay sai, và mọi thuật toán bị tính ngân sách giống hệt nhau.
"""
from __future__ import annotations

import numpy as np

from . import conventions as C


class BudgetExhausted(Exception):
    """Gọi evaluate() khi đã hết ngân sách FES, hoặc khi đã đạt E < 1e-8.

    Thuật toán KHÔNG được bắt ngoại lệ này: runner bắt nó để kết thúc lần chạy.
    """


class OutOfBoundsError(ValueError):
    """Nghiệm nằm ngoài miền tìm kiếm. Thuật toán phải sửa biên trước khi đánh giá."""


class Problem:
    """Bài toán tối ưu nhìn từ phía thuật toán.

    Thuật toán được đọc: dim, lb, ub, max_fes, fes, remaining, progress, exhausted.
    Thuật toán chỉ được gọi: evaluate(X).
    Các thuộc tính còn lại (best_error, curve(), ...) dành cho runner.
    """

    def __init__(self, func, max_fes: int, *, stop_at_target: bool = C.STOP_AT_TARGET):
        self.dim = int(func.dim)
        self.lb = np.full(self.dim, float(func.lb))
        self.ub = np.full(self.dim, float(func.ub))
        self.lb.setflags(write=False)
        self.ub.setflags(write=False)
        self.max_fes = int(max_fes)

        self._func = func
        self._f_opt = float(func.f_opt)  # thuật toán không được đọc giá trị này
        self._stop_at_target = stop_at_target
        self._fes = 0
        self._stopped = False

        self.best_error = np.inf
        self.best_x: np.ndarray | None = None
        self.fes_to_target: int | None = None  # FES khi lần đầu đạt E < 1e-8

        self.checkpoints = C.checkpoints(self.max_fes)
        self._curve = np.full(len(self.checkpoints), np.nan)
        self._next_cp = 0

    # --- Trạng thái ngân sách --------------------------------------------------
    @property
    def fes(self) -> int:
        """Số lần đánh giá hàm đã dùng."""
        return self._fes

    @property
    def remaining(self) -> int:
        """Số lần đánh giá còn lại (0 nếu đã dừng vì đạt E < 1e-8)."""
        return 0 if self._stopped else self.max_fes - self._fes

    @property
    def exhausted(self) -> bool:
        """True khi phải dừng: hết ngân sách hoặc đã đạt E < 1e-8."""
        return self.remaining <= 0

    @property
    def progress(self) -> float:
        """fes / max_fes trong [0, 1]. Dùng giá trị này cho mọi lịch giảm tham số."""
        return min(self._fes / self.max_fes, 1.0)

    # --- Đánh giá ------------------------------------------------------------
    def evaluate(self, X):
        """Đánh giá một nghiệm (shape (D,)) hoặc một lô nghiệm (shape (n, D)).

        Trả về float với một nghiệm, mảng (n,) với một lô. Nếu lô vượt quá
        ngân sách còn lại, chỉ các nghiệm đầu được đánh giá; phần còn lại nhận
        giá trị inf và lần chạy kết thúc.
        """
        X = np.asarray(X, dtype=float)
        single = X.ndim == 1
        batch = X.reshape(1, -1) if single else X
        if batch.ndim != 2 or batch.shape[1] != self.dim:
            raise ValueError(f"evaluate() cần shape ({self.dim},) hoặc (n, {self.dim}), nhận {X.shape}")
        if self.exhausted:
            raise BudgetExhausted(f"đã dùng {self._fes}/{self.max_fes} FES")
        if not np.all(np.isfinite(batch)):
            raise ValueError("nghiệm chứa NaN hoặc inf")
        if np.any(batch < self.lb) or np.any(batch > self.ub):
            raise OutOfBoundsError(
                "nghiệm nằm ngoài miền tìm kiếm; gọi repair_bounds() trước khi đánh giá")

        k = min(len(batch), self.remaining)
        f = np.full(len(batch), np.inf)
        if k > 0:
            values = np.asarray(self._func(batch[:k]), dtype=float).reshape(k)
            if not np.all(np.isfinite(values)):
                raise RuntimeError("hàm benchmark trả về NaN/inf trong miền tìm kiếm")
            f[:k] = values
            self._record(values - self._f_opt, batch[:k])
        return float(f[0]) if single else f

    def _record(self, errors: np.ndarray, X: np.ndarray) -> None:
        start = self._fes
        end = start + len(errors)

        # Đường hội tụ: sai số tốt nhất sau đúng c lần đánh giá, với mỗi mốc c.
        running_best = np.minimum.accumulate(errors)
        cps = self.checkpoints
        while self._next_cp < len(cps) and cps[self._next_cp] <= end:
            pos = cps[self._next_cp] - start - 1
            self._curve[self._next_cp] = min(self.best_error, running_best[pos])
            self._next_cp += 1

        i = int(np.argmin(errors))
        if errors[i] < self.best_error:
            self.best_error = float(errors[i])
            self.best_x = X[i].copy()

        if self.fes_to_target is None:
            hits = np.flatnonzero(errors < C.ERROR_ZERO_THRESHOLD)
            if hits.size:
                self.fes_to_target = start + int(hits[0]) + 1

        self._fes = end
        if self._stop_at_target and self.fes_to_target is not None:
            self._stopped = True

    # --- Dành cho runner -----------------------------------------------------
    def curve(self) -> tuple[np.ndarray, np.ndarray]:
        """(các mốc FES, sai số tốt nhất tại mỗi mốc).

        Các mốc chưa tới (do dừng sớm) được lấp bằng sai số tốt nhất cuối cùng.
        """
        values = self._curve.copy()
        values[self._next_cp:] = self.best_error
        return self.checkpoints.copy(), values
