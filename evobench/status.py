"""Tiến độ kết quả: mỗi (bộ hàm, D, thuật toán) đã có bao nhiêu lần chạy hợp lệ.

    python -m evobench.status                 # đọc results/
    python -m evobench.status --results D:/ket_qua_may_khac

Một lần chạy được tính là hợp lệ khi đúng ngân sách, budget_ok và đúng bản cài hàm
benchmark hiện hành (như analysis.py). "Lần chạy đủ" = số chỉ số run mà MỌI hàm của bộ
đều đã có, tức số lần chạy dùng được cho kiểm định ghép cặp.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from . import conventions as C
from .benchmarks import BENCHMARK_IMPL


def collect(results: Path):
    done = defaultdict(lambda: defaultdict(set))       # (suite, dim, algo) -> run -> {fid}
    invalid = 0
    for path in Path(results).glob("*/D*/*/F*_run*.json"):
        r = json.loads(path.read_text(encoding="utf-8"))
        ok = (r["budget_ok"] and r["max_fes"] == C.max_fes(r["suite"], r["dim"])
              and (r["suite"] == "toy" or r.get("benchmark") == BENCHMARK_IMPL))
        if ok:
            done[(r["suite"], r["dim"], r["algo"])][r["run"]].add(r["fid"])
        else:
            invalid += 1
    return done, invalid


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Tiến độ kết quả thực nghiệm.")
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args(argv)
    done, invalid = collect(args.results)
    if not done:
        print(f"chưa có kết quả hợp lệ trong {args.results}/")
    print(f"{'bộ hàm':8s} {'D':>4s} {'thuật toán':12s} {'lần chạy đủ':>12s} {'tệp':>12s}")
    for (suite, dim, algo) in sorted(done):
        runs = done[(suite, dim, algo)]
        n_funcs = len(C.SUITES[suite].funcs)
        complete = sum(len(fids) == n_funcs for fids in runs.values())
        files = sum(len(fids) for fids in runs.values())
        print(f"{suite:8s} {dim:4d} {algo:12s} {complete:6d}/{C.N_RUNS:<5d} "
              f"{files:6d}/{C.N_RUNS * n_funcs:<5d}")
    if invalid:
        print(f"\n{invalid} tệp không hợp lệ (sai ngân sách, budget_ok = false hoặc bản cài "
              "hàm benchmark khác) bị bỏ qua")
    return 0


if __name__ == "__main__":
    sys.exit(main())
