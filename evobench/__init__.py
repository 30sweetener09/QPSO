"""Khung đánh giá chung cho đồ án QPSO (CEC2017 / CEC2022). Xem QUY_UOC.md."""
import os

# Mỗi lần chạy dùng một luồng: thời gian CPU so sánh được giữa các thuật toán,
# và chạy song song nhiều tiến trình không tranh luồng BLAS. Phải đặt trước khi
# import numpy. Muốn đổi thì đặt biến môi trường trước khi chạy.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from .optimizer import Optimizer, available_optimizers, get_optimizer, register, repair_bounds  # noqa: E402
from .problem import BudgetExhausted, OutOfBoundsError, Problem  # noqa: E402

__all__ = [
    "BudgetExhausted", "Optimizer", "OutOfBoundsError", "Problem",
    "available_optimizers", "get_optimizer", "register", "repair_bounds",
]
