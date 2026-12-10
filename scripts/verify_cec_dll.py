"""Đối chiếu bản NumPy (evobench/cec.py) với code C chính thức của CEC khi chạy thật.

    python -m evobench.build_native                       # build DLL (một lần)
    python scripts/verify_cec_dll.py --suite cec2017
    python scripts/verify_cec_dll.py --suite cec2022

Với mỗi D và mỗi hàm của bộ, so sai số E = f - f* trên: 100 điểm ngẫu nhiên đều trong
[-100, 100]^D, 50 điểm gần tối ưu (x* + nhiễu cỡ 1) và chính x* (x* lấy từ bản NumPy).
Sai lệch tương đối = |E_numpy - E_C| / max(|E_C|, 1e-12); riêng tại x* dùng sai lệch tuyệt
đối, vì cả hai đều gần 0. Ghi bảng vào report/verify_<suite>_dll.md; mã thoát 1 nếu có
trường hợp vượt ngưỡng.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evobench import conventions as C  # noqa: E402
from evobench.benchmarks import OFFICIAL  # noqa: E402
from evobench.cec import CECFunction  # noqa: E402

TOL = 1e-9


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Đối chiếu bản NumPy với DLL code C chính thức.")
    ap.add_argument("--suite", choices=sorted(OFFICIAL), default="cec2017")
    args = ap.parse_args(argv)
    suite, spec = args.suite, C.SUITES[args.suite]

    rng = np.random.default_rng(2026)
    table, worst_all = {}, 0.0
    for dim in spec.dims:
        for fid in spec.funcs:
            ref = OFFICIAL[suite](fid, dim)
            mine = CECFunction(suite, fid, dim)
            x_opt = mine.x_opt
            X = np.vstack([rng.uniform(-100, 100, (100, dim)),
                           np.clip(x_opt + rng.normal(0, 1, (50, dim)), -100, 100),
                           x_opt[None, :]])
            e_ref = ref(X) - ref.f_opt
            e_mine = mine(X) - mine.f_opt
            rel = np.abs(e_mine - e_ref) / np.maximum(np.abs(e_ref), 1e-12)
            rel[-1] = abs(e_mine[-1] - e_ref[-1])
            worst = float(rel.max())
            worst_all = max(worst_all, worst)
            table[(dim, fid)] = worst
            flag = "" if worst < TOL else "   <-- KHÁC"
            print(f"{suite} D={dim:3d} F{fid:<2d}: sai lệch lớn nhất {worst:.2e}; "
                  f"E(x*) theo code C = {e_ref[-1]:.2e}{flag}", flush=True)

    bad = [k for k, w in table.items() if w >= TOL]
    lines = [f"# Đối chiếu bản NumPy với code C chính thức của {suite.upper()} (DLL)", "",
             f"Tạo bằng `python scripts/verify_cec_dll.py --suite {suite}`. Mỗi ô: sai lệch "
             "tương đối lớn nhất của sai số E trên 151 điểm (100 ngẫu nhiên, 50 gần tối ưu, x*; "
             f"tại x* là sai lệch tuyệt đối); ngưỡng chấp nhận {TOL:g}.", "",
             "| Hàm | " + " | ".join(f"D={d}" for d in spec.dims) + " |",
             "|---|" + "---|" * len(spec.dims)]
    for fid in spec.funcs:
        lines.append(f"| F{fid} | " + " | ".join(f"{table[(d, fid)]:.1e}" for d in spec.dims) + " |")
    lines += ["", f"Sai lệch lớn nhất trên mọi trường hợp: {worst_all:.2e}. "
              + ("Mọi trường hợp khớp." if not bad else f"Khác ở (D, hàm): {bad}.")]
    out = ROOT / "report" / f"verify_{suite}_dll.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nsai lệch lớn nhất: {worst_all:.2e}; {len(bad)} trường hợp khác; đã ghi {out}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
