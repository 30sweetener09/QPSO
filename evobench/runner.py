"""Chạy thực nghiệm và lưu kết quả: một file JSON cho mỗi lần chạy.

Ví dụ:
    python -m evobench.runner --algo random_search --suite toy --runs 0 1 2
    python -m evobench.runner --algo qpso --suite cec2017 --dims 10 --jobs 8
    python -m evobench.runner --algo qpso --suite cec2017 --dims 10 --funcs 1 --param alpha_end=0.4

Kết quả đã có được bỏ qua, nên chạy lại cùng lệnh sẽ tiếp tục phần còn dang dở.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import conventions as C
from .benchmarks import BENCHMARK_IMPL, get_function
from .optimizer import get_optimizer
from .problem import BudgetExhausted, Problem

DEFAULT_OUT = Path("results")
DEBUG_OUT = Path("results_debug")


def result_path(out_dir: Path, algo: str, suite: str, dim: int, fid: int, run: int) -> Path:
    return Path(out_dir) / suite / f"D{dim}" / algo / f"F{fid:02d}_run{run:02d}.json"


def run_single(algo: str, suite: str, fid: int, dim: int, run: int,
               params: dict[str, Any] | None = None, max_fes: int | None = None) -> dict[str, Any]:
    """Chạy một lần và trả về bản ghi kết quả (dict ghi được ra JSON)."""
    C.validate(suite, fid, dim)
    budget = int(max_fes) if max_fes is not None else C.max_fes(suite, dim)
    problem = Problem(get_function(suite, fid, dim), budget)
    optimizer = get_optimizer(algo, **(params or {}))
    seed = C.run_seed(suite, fid, dim, run)
    rng = np.random.default_rng(seed)

    cpu0, wall0 = time.process_time(), time.perf_counter()
    try:
        optimizer.run(problem, rng)
    except BudgetExhausted:
        pass
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0

    checkpoints, curve = problem.curve()
    return {
        "algo": algo,
        "params": optimizer.params,
        "suite": suite,
        "fid": fid,
        "dim": dim,
        "run": run,
        "seed": seed,
        "benchmark": BENCHMARK_IMPL,
        "max_fes": budget,
        "fes_used": problem.fes,
        # False nghĩa là thuật toán dừng trước khi hết ngân sách: lỗi cần sửa.
        "budget_ok": problem.exhausted,
        "final_error": problem.best_error,  # chưa làm tròn; dùng C.clean_error khi thống kê
        "fes_to_target": problem.fes_to_target,
        "checkpoints_fes": checkpoints.tolist(),
        "curve_error": [float(f"{v:.6g}") for v in curve],
        "cpu_time_s": cpu,
        "wall_time_s": wall,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def save_result(result: dict[str, Any], path: Path) -> None:
    """Ghi qua file tạm rồi đổi tên, để không bao giờ có file kết quả ghi dở."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _work(task: tuple, params: dict, max_fes: int | None, out_dir: str) -> str:
    algo, suite, fid, dim, run = task
    result = run_single(algo, suite, fid, dim, run, params, max_fes)
    save_result(result, result_path(Path(out_dir), algo, suite, dim, fid, run))
    line = (f"{algo} {suite} D{dim} F{fid:02d} run{run:02d}  err={result['final_error']:.3e}  "
            f"fes={result['fes_used']}  {result['wall_time_s']:.1f}s")
    if not result["budget_ok"]:
        line += "  ⚠ thuật toán dừng trước khi hết ngân sách"
    return line


def _parse_params(items: list[str]) -> dict[str, Any]:
    params = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep:
            raise SystemExit(f"--param cần dạng KEY=VALUE, nhận '{item}'")
        try:
            params[key] = json.loads(raw)
        except json.JSONDecodeError:
            params[key] = raw
    return params


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Chạy thực nghiệm theo giao thức của nhóm.")
    ap.add_argument("--algo", required=True, nargs="+",
                    help="một hoặc nhiều thuật toán; nhiều thuật toán thì chạy xen kẽ theo "
                         "lần chạy (run 0 của mọi thuật toán và hàm trước, rồi run 1, ...)")
    ap.add_argument("--suite", required=True, choices=sorted(C.SUITES))
    ap.add_argument("--dims", type=int, nargs="+", help="mặc định: mọi D của bộ hàm")
    ap.add_argument("--funcs", type=int, nargs="+", help="mặc định: mọi hàm của bộ hàm")
    ap.add_argument("--runs", type=int, nargs="+", help="chỉ số lần chạy 0..29 (mặc định: tất cả)")
    ap.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                    help="ghi đè một siêu tham số; giá trị đọc theo JSON")
    ap.add_argument("--jobs", type=int, default=1, help="số tiến trình chạy song song")
    ap.add_argument("--out", type=Path, help=f"thư mục kết quả (mặc định {DEFAULT_OUT}/)")
    ap.add_argument("--max-fes", type=int,
                    help=f"CHỈ để debug: ghi đè ngân sách; kết quả mặc định vào {DEBUG_OUT}/")
    ap.add_argument("--overwrite", action="store_true", help="chạy lại cả kết quả đã có")
    args = ap.parse_args(argv)

    spec = C.SUITES[args.suite]
    dims = args.dims or list(spec.dims)
    funcs = args.funcs or list(spec.funcs)
    runs = args.runs if args.runs is not None else list(range(C.N_RUNS))
    for dim in dims:
        for fid in funcs:
            C.validate(args.suite, fid, dim)
    if any(not 0 <= r < C.N_RUNS for r in runs):
        raise SystemExit(f"chỉ số lần chạy phải trong 0..{C.N_RUNS - 1}")

    if args.param and len(args.algo) > 1:
        raise SystemExit("--param chỉ dùng được khi chạy một thuật toán")
    # Tạo thử optimizer để kiểm tra tên thuật toán và tên tham số ngay từ đầu.
    params = {a: get_optimizer(a, **_parse_params(args.param)).params for a in args.algo}
    params_json = {a: json.loads(json.dumps(p)) for a, p in params.items()}
    out_dir = args.out or (DEBUG_OUT if args.max_fes else DEFAULT_OUT)
    if args.max_fes:
        print(f"⚠ --max-fes={args.max_fes}: không đúng giao thức, kết quả ghi vào {out_dir}/")

    # Thứ tự: theo D, rồi theo lần chạy, rồi thuật toán, rồi hàm. Dừng giữa chừng vẫn
    # có dữ liệu cân bằng giữa các thuật toán (cùng số lần chạy cho mọi cặp).
    todo = []
    for dim in dims:
        budget = args.max_fes or C.max_fes(args.suite, dim)
        for run in runs:
            for algo in args.algo:
                for fid in funcs:
                    path = result_path(out_dir, algo, args.suite, dim, fid, run)
                    if path.exists() and not args.overwrite:
                        old = json.loads(path.read_text(encoding="utf-8"))
                        if (old["params"] != params_json[algo] or old["max_fes"] != budget
                                or old.get("benchmark") != BENCHMARK_IMPL):
                            raise SystemExit(f"{path} đã có nhưng với tham số, ngân sách hoặc "
                                             "bản cài hàm benchmark khác; dùng --overwrite "
                                             "hoặc --out khác")
                        continue
                    todo.append((algo, args.suite, fid, dim, run))

    print(f"{len(todo)} lần chạy cần làm, kết quả ghi vào {out_dir}/")
    failures = 0
    if args.jobs <= 1:
        for i, task in enumerate(todo, 1):
            try:
                line = _work(task, params[task[0]], args.max_fes, str(out_dir))
                print(f"[{i}/{len(todo)}] {line}", flush=True)
            except Exception:
                failures += 1
                print(f"[{i}/{len(todo)}] LỖI {task}\n{traceback.format_exc()}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(_work, task, params[task[0]], args.max_fes, str(out_dir)): task
                       for task in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                try:
                    print(f"[{i}/{len(todo)}] {fut.result()}", flush=True)
                except Exception:
                    failures += 1
                    print(f"[{i}/{len(todo)}] LỖI {futures[fut]}\n{traceback.format_exc()}", flush=True)

    if failures:
        print(f"{failures} lần chạy bị lỗi")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
