"""Ablation cho EAD-QPSO: bỏ lần lượt từng thành phần E, A, D và so với QPSO gốc.

    python scripts/ablation.py --runs 10 --jobs 2           # chạy (tiếp tục được) rồi tổng hợp
    python scripts/ablation.py --runs 10 --summary-only     # chỉ tổng hợp

Mỗi cấu hình ghi kết quả vào results_ablation/<cấu hình>/ bằng runner chuẩn (cùng seed,
cùng ngân sách đầy đủ). Bảng tổng hợp ghi vào report/ablation_<suite>_D<dim>.md:
sai số trung bình từng hàm, hạng trung bình (Friedman) và Wilcoxon của bản đủ so với
từng biến thể.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evobench import conventions as C  # noqa: E402
from evobench import runner  # noqa: E402
from evobench.analysis import _md, compare_pair  # noqa: E402
from evobench.benchmarks import BENCHMARK_IMPL  # noqa: E402

CONFIGS = {
    "QPSO": ("qpso", []),
    "EAD": ("ead_qpso", []),
    "EAD-E": ("ead_qpso", ["elite_attractor=false"]),
    "EAD-A": ("ead_qpso", ["adaptive_alpha=false"]),
    "EAD-D": ("ead_qpso", ["de_refine=false"]),
}


def run_all(suite, dim, runs, jobs, out):
    for name, (algo, params) in CONFIGS.items():
        argv = ["--algo", algo, "--suite", suite, "--dims", str(dim),
                "--runs", *map(str, runs), "--jobs", str(jobs), "--out", str(out / name)]
        for p in params:
            argv += ["--param", p]
        print(f"== {name}")
        runner.main(argv)


def load(suite, dim, out):
    rows = []
    for name in CONFIGS:
        for path in (out / name / suite / f"D{dim}").glob("*/F*_run*.json"):
            r = json.loads(path.read_text(encoding="utf-8"))
            if r["budget_ok"] and r["max_fes"] == C.max_fes(suite, dim) \
                    and r.get("benchmark") == BENCHMARK_IMPL:
                rows.append({"config": name, "fid": r["fid"], "run": r["run"],
                             "error": float(C.clean_error(r["final_error"]))})
    return pd.DataFrame(rows)


def summarize(df, suite, dim, path):
    from scipy.stats import friedmanchisquare
    counts = df.groupby(["fid", "run"])["config"].nunique()
    full = counts[counts == len(CONFIGS)].index
    df = df.set_index(["fid", "run"]).loc[full].reset_index()
    n_runs = df.groupby("fid")["run"].nunique()
    means = df.groupby(["fid", "config"])["error"].mean().unstack("config")[list(CONFIGS)]
    ranks = means.rank(axis=1, method="average")
    stat, p = friedmanchisquare(*[means[c].to_numpy() for c in means.columns])

    def tally_vs(ref):
        rows = []
        for other in CONFIGS:
            if other == ref:
                continue
            tally = {"+": 0, "=": 0, "-": 0}
            for fid, d in df.groupby("fid"):
                w = d.pivot(index="run", columns="config", values="error")
                tally[compare_pair(w[ref].to_numpy(), w[other].to_numpy())[1]] += 1
            rows.append({f"{ref} so với": other, **tally})
        return pd.DataFrame(rows).set_index(f"{ref} so với")

    fmt = means.map(lambda v: f"{v:.3E}")
    text = (f"# Ablation EAD-QPSO, {suite} D={dim}, {n_runs.min()}-{n_runs.max()} lần chạy mỗi hàm\n\n"
            "EAD: bản đủ (E + A + D). EAD-E: bỏ điểm hút ưu tú; EAD-A: bỏ α thích nghi; EAD-D: "
            "bỏ tinh chỉnh DE. **EAD-A chính là ED-QPSO, thuật toán đề xuất** (chốt 08/12/2026; "
            "`ed_qpso` trùng từng bit với cấu hình này).\n\n"
            "## Hạng trung bình (theo sai số trung bình từng hàm, nhỏ hơn là tốt hơn)\n\n"
            + _md(ranks.mean().rename("hạng trung bình").sort_values())
            + f"\n\nFriedman: chi2 = {stat:.2f}, p = {p:.3g}\n\n"
            "## Wilcoxon signed-rank (α = 0.05), ghép cặp theo lần chạy\n\n"
            "+ : cấu hình bên trái tốt hơn, = : tương đương, - : kém hơn (số hàm)\n\n"
            "### ED-QPSO (EAD-A) so với từng cấu hình\n\n" + _md(tally_vs("EAD-A"))
            + "\n\n### EAD bản đủ so với từng cấu hình\n\n" + _md(tally_vs("EAD"))
            + "\n\n## Sai số trung bình\n\n" + _md(fmt) + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(text)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="cec2017")
    ap.add_argument("--dim", type=int, default=10)
    ap.add_argument("--runs", type=int, default=10, help="số lần chạy (0..runs-1)")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "results_ablation")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if not args.summary_only:
        run_all(args.suite, args.dim, range(args.runs), args.jobs, args.out)
    summarize(load(args.suite, args.dim, args.out), args.suite, args.dim,
              ROOT / "report" / f"ablation_{args.suite}_D{args.dim}.md")


if __name__ == "__main__":
    main()
