"""Lớp cơ sở cho mọi thuật toán, registry tên thuật toán, và tiện ích sửa biên."""
from __future__ import annotations

import importlib
import pkgutil
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

if TYPE_CHECKING:
    from .problem import Problem


class Optimizer(ABC):
    """Mọi thuật toán kế thừa lớp này và được đăng ký bằng @register("ten").

    - `defaults`: TẤT CẢ siêu tham số và giá trị mặc định (theo bài gốc).
      Chỉ dùng kiểu Python thuần (int, float, str, bool, list) để ghi được ra JSON.
    - `run(problem, rng)`: tối ưu đến khi problem.exhausted.
    """

    name: ClassVar[str] = ""
    defaults: ClassVar[dict[str, Any]] = {}

    def __init__(self, **params: Any):
        unknown = sorted(set(params) - set(self.defaults))
        if unknown:
            raise TypeError(f"{type(self).__name__}: tham số không tồn tại {unknown}; "
                            f"tham số hợp lệ: {sorted(self.defaults)}")
        self.params: dict[str, Any] = {**self.defaults, **params}

    @abstractmethod
    def run(self, problem: Problem, rng: np.random.Generator) -> None:
        """Tối ưu `problem` cho đến khi problem.exhausted.

        Không cần trả về gì: Problem tự ghi nghiệm tốt nhất và đường hội tụ.
        Mọi số ngẫu nhiên phải lấy từ `rng`.
        """


_REGISTRY: dict[str, type[Optimizer]] = {}


def register(name: str):
    """Decorator đăng ký một thuật toán dưới tên `name` (chữ thường, gạch dưới)."""
    def decorator(cls: type[Optimizer]) -> type[Optimizer]:
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(f"tên thuật toán '{name}' đã được đăng ký trong "
                             f"{_REGISTRY[name].__module__}")
        cls.name = name
        _REGISTRY[name] = cls
        return cls
    return decorator


def _load_algorithms() -> None:
    """Import mọi module trong evobench/algorithms/ (trừ file bắt đầu bằng _)."""
    from . import algorithms
    for module in pkgutil.iter_modules(algorithms.__path__):
        if not module.name.startswith("_"):
            importlib.import_module(f"{algorithms.__name__}.{module.name}")


def available_optimizers() -> list[str]:
    _load_algorithms()
    return sorted(_REGISTRY)


def get_optimizer(name: str, **params: Any) -> Optimizer:
    _load_algorithms()
    if name not in _REGISTRY:
        raise KeyError(f"không có thuật toán '{name}'; các thuật toán: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**params)


def repair_bounds(X, lb, ub, method: str = "clip", *, parent=None,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    """Đưa nghiệm về trong [lb, ub]. Trả về mảng mới, không sửa X.

    clip      cắt về biên gần nhất (mặc định của nhóm)
    reflect   phản xạ qua biên, rồi cắt nếu vẫn vượt
    random    tọa độ vi phạm được lấy ngẫu nhiên đều trong [lb, ub] (cần rng)
    midpoint  tọa độ vi phạm = (parent + biên) / 2, kiểu L-SHADE (cần parent)
    """
    X = np.array(X, dtype=float)
    lo = np.broadcast_to(np.asarray(lb, dtype=float), X.shape)
    hi = np.broadcast_to(np.asarray(ub, dtype=float), X.shape)
    below, above = X < lo, X > hi

    if method == "clip":
        return np.clip(X, lo, hi)
    if method == "reflect":
        X = np.where(below, 2 * lo - X, X)
        X = np.where(above, 2 * hi - X, X)
        return np.clip(X, lo, hi)
    if method == "random":
        if rng is None:
            raise ValueError("method='random' cần truyền rng")
        bad = below | above
        X[bad] = rng.uniform(lo[bad], hi[bad])
        return X
    if method == "midpoint":
        if parent is None:
            raise ValueError("method='midpoint' cần truyền parent")
        P = np.broadcast_to(np.asarray(parent, dtype=float), X.shape)
        X = np.where(below, (P + lo) / 2, X)
        X = np.where(above, (P + hi) / 2, X)
        return X
    raise ValueError(f"method không hợp lệ: {method}")
