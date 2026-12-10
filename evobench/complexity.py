"""Độ phức tạp tính toán theo quy định của CEC2017 (mục "Algorithm Complexity").

    python -m evobench.complexity --suite cec2017 --dims 10 30 50 100
    python -m evobench.complexity --algos qpso ed_qpso --dims 10 --repeats 5

- T0: thời gian chạy vòng lặp chuẩn (10⁶ lần: x = 0.55 + i; x = x + x; x = x/2; x = x·x;
  x = √x; x = ln x; x = eˣ; x = x/(x + 2)).
- T1: thời gian 200 000 lần đánh giá hàm F18 (CEC2017) ở chiều D.
- T2: thời gian trọn một lần chạy thuật toán với 200 000 lần đánh giá F18 ở chiều D;
  T̂2 là trung bình của `--repeats` (mặc định 5) lần.
- Báo cáo T0, T1, T̂2 và (T̂2 − T1)/T0.

Khác biệt cần ghi rõ trong báo cáo:
- Đo bằng thời gian CPU của tiến trình (một luồng), trong Python, nên T0 lớn hơn nhiều so
  với khi đo bằng C; tỷ số (T̂2 − T1)/T0 chỉ so được giữa các thuật toán của nhóm.
- T1 đánh giá theo lô `--batch` điểm (mặc định 50, cỡ quần thể điển hình), vì mọi thuật
  toán trong khung đều đánh giá theo lô; đánh giá từng điểm sẽ làm T1 bị chi phí gọi hàm
  Python lấn át.
- Không dừng sớm khi đạt ngưỡng 1e-8 (để mọi thuật toán dùng đủ 200 000 lần đánh giá).
- ⚠ Với CEC2022, kiểm tra lại trong tài liệu kỹ thuật hàm nào được dùng cho T1, T2
  (`--fid`); mặc định ở đây là F18 cho CEC2017 và F1 cho CEC2022.
- Đo khi máy không chạy việc gì khác.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

from . import conventions as C
from .benchmarks import get_function
from .optimizer import get_optimizer
from .problem import BudgetExhausted, Problem

N_EVALS = 200_000
DEFAULT_FID = {"cec2017": 18, "cec2022": 1}


def t0() -> float:
    start = time.process_time()
    for i in range(1, 1_000_001):
        x = 0.55 + float(i)
        x = x + x
        x = x / 2
        x = x * x
        x = math.sqrt(x)
        x = math.log(x)
        x = math.exp(x)
        x = x / (x + 2)
    return time.process_time() - start


def t1(suite: str, fid: int, dim: int, batch: int) -> float:
    f = get_function(suite, fid, dim)
    X = np.random.default_rng(0).uniform(f.lb, f.ub, (batch, dim))
    start = time.process_time()
    for _ in range(N_EVALS // batch):
        f(X)
    return time.process_time() - start


def t2(algo: str, suite: str, fid: int, dim: int, repeat: int) -> float:
    problem = Problem(get_function(suite, fid, dim), N_EVALS, stop_at_target=False)
    rng = np.random.default_rng(C.run_seed(suite, fid, dim, repeat))
    optimizer = get_optimizer(algo)
    start = time.process_time()
    try:
        optimizer.run(problem, rng)
    except BudgetExhausted:
        pass
    return time.process_time() - start


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Độ phức tạp tính toán T0, T1, T2 theo CEC.")
    ap.add_argument("--suite", default="cec2017", choices=["cec2017", "cec2022"])
    ap.add_argument("--fid", type=int)
    ap.add_argument("--dims", type=int, nargs="+")
    ap.add_argument("--algos", nargs="+")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    fid = args.fid or DEFAULT_FID[args.suite]
    dims = args.dims or list(C.SUITES[args.suite].dims)
    algos = args.algos or list(C.MAIN_ALGOS)
    out = args.out or Path("report") / f"complexity_{args.suite}.md"

    base = t0()
    print(f"T0 = {base:.3f} s")
    lines = [f"# Độ phức tạp tính toán, {args.suite} F{fid}, 200 000 FES, "
             f"T̂2 trung bình {args.repeats} lần\n",
             f"T0 = {base:.3f} s (CPU, Python)\n",
             "| Thuật toán | D | T1 (s) | T̂2 (s) | (T̂2 − T1)/T0 |", "|---|---|---|---|---|"]
    for dim in dims:
        time1 = t1(args.suite, fid, dim, args.batch)
        print(f"D={dim}: T1 = {time1:.3f} s")
        for algo in algos:
            time2 = float(np.mean([t2(algo, args.suite, fid, dim, k) for k in range(args.repeats)]))
            ratio = (time2 - time1) / base
            print(f"  {algo:10s} T̂2 = {time2:8.3f} s  (T̂2 - T1)/T0 = {ratio:8.2f}")
            lines.append(f"| {algo} | {dim} | {time1:.3f} | {time2:.3f} | {ratio:.2f} |")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"đã ghi {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
