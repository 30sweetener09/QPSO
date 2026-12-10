"""Thống kê và biểu đồ từ thư mục kết quả.

    python -m evobench.analysis --suite cec2017 --dim 10
    python -m evobench.analysis --suite cec2017 --dim 10 --proposed ed_qpso --plot-funcs 1 5 10 22

Đầu ra (mặc định report/<suite>_D<dim>/):
- stats.csv: Best, Worst, Mean, Std, Median, SR (tỷ lệ thành công E <= 1e-8) cho mỗi
  (hàm, thuật toán); stats_mean_std.md: bảng Mean (Std) dạng markdown.
- wilcoxon.csv, wilcoxon_summary.md: thuật toán đề xuất so với từng thuật toán khác,
  Wilcoxon signed-rank ghép cặp theo lần chạy, α = 0.05, ký hiệu + / = / -.
- friedman.md: hạng trung bình (theo Mean của từng hàm) và kiểm định Friedman.
- cpu_time.csv: thời gian CPU trung bình mỗi lần chạy và tổng cho 30 lần chạy.
- convergence_F*.png: đường hội tụ theo trung vị sai số (thang log10, sàn 1e-8); vùng
  Q1-Q3 chỉ vẽ cho thuật toán đề xuất. Màu cố định theo thuật toán (bảng STYLE).
- boxplot_F*.png: phân bố sai số cuối của các thuật toán.

Quy tắc (QUY_UOC.md mục 6): chỉ dùng kết quả đúng ngân sách, budget_ok và đúng bản cài
hàm benchmark hiện hành (trường "benchmark"); làm tròn
E < 1e-8 về 0 trước mọi thống kê; Std chia cho số lần chạy (ddof=0); với kiểm định ghép
cặp và xếp hạng, chỉ dùng các lần chạy mà mọi thuật toán đều có.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import conventions as C
from .benchmarks import BENCHMARK_IMPL


def load_results(results_dir: Path, suite: str, dim: int) -> pd.DataFrame:
    rows = []
    budget = C.max_fes(suite, dim)
    for path in sorted((Path(results_dir) / suite / f"D{dim}").glob("*/F*_run*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if r["max_fes"] != budget or not r["budget_ok"]:
            continue
        if suite != "toy" and r.get("benchmark") != BENCHMARK_IMPL:
            continue  # kết quả của bản cài hàm khác (ví dụ opfunu): không trộn
        rows.append({"algo": r["algo"], "fid": r["fid"], "run": r["run"],
                     "error": float(C.clean_error(r["final_error"])),
                     "cpu_time_s": r["cpu_time_s"], "fes_to_target": r["fes_to_target"],
                     "checkpoints": r["checkpoints_fes"], "curve": r["curve_error"]})
    if not rows:
        raise SystemExit(f"không có kết quả hợp lệ trong {results_dir}/{suite}/D{dim}")
    return pd.DataFrame(rows)


def common_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Giữ, cho mỗi hàm, các lần chạy mà MỌI thuật toán đều có."""
    algos = df["algo"].nunique()
    counts = df.groupby(["fid", "run"])["algo"].nunique()
    full = counts[counts == algos].index
    return df.set_index(["fid", "run"]).loc[full].reset_index()


def descriptive(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["fid", "algo"])["error"]
    out = pd.DataFrame({
        "runs": g.size(),
        "best": g.min(), "worst": g.max(), "mean": g.mean(),
        "std": g.apply(lambda e: float(np.std(e, ddof=0))),
        "median": g.median(),
        "sr_percent": g.apply(lambda e: 100.0 * float(np.mean(e == 0.0))),
    })
    return out.reset_index()


def compare_pair(a, b, alpha: float = 0.05) -> tuple[float, str]:
    """Wilcoxon signed-rank ghép cặp của a so với b (sai số, nhỏ hơn là tốt hơn).

    Trả về (p, dấu): "+" a tốt hơn có ý nghĩa, "-" a kém hơn có ý nghĩa, "=" không khác
    biệt. Hướng xét theo trung vị, trung vị bằng nhau thì theo trung bình; nếu cả hai đều
    bằng nhau thì là "=". Nhờ vậy compare_pair(a, b) và compare_pair(b, a) luôn ngược dấu.
    """
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if np.all(a == b):
        return 1.0, "="
    p = float(wilcoxon(a, b, zero_method="wilcox").pvalue)
    if p >= alpha:
        return p, "="
    key_a, key_b = (np.median(a), a.mean()), (np.median(b), b.mean())
    if key_a == key_b:
        return p, "="
    return p, "+" if key_a < key_b else "-"


def wilcoxon_table(df: pd.DataFrame, proposed: str, alpha: float = 0.05) -> pd.DataFrame:
    rows = []
    for fid, dff in df.groupby("fid"):
        wide = dff.pivot(index="run", columns="algo", values="error")
        if proposed not in wide:
            continue
        for other in wide.columns.drop(proposed):
            a, b = wide[proposed].to_numpy(), wide[other].to_numpy()
            p, sign = compare_pair(a, b, alpha)
            rows.append({"fid": fid, "vs": other, "n_runs": len(a), "p_value": p, "result": sign})
    return pd.DataFrame(rows)


def friedman(df: pd.DataFrame) -> tuple[pd.Series, float, float]:
    from scipy.stats import friedmanchisquare
    means = df.groupby(["fid", "algo"])["error"].mean().unstack("algo")
    ranks = means.rank(axis=1, method="average")
    mean_rank = ranks.mean().sort_values()
    if means.shape[1] >= 3 and means.shape[0] >= 2:
        stat, p = friedmanchisquare(*[means[c].to_numpy() for c in means.columns])
    else:
        stat, p = float("nan"), float("nan")
    return mean_rank, float(stat), float(p)


# Màu gắn cố định theo thuật toán (không theo thứ hạng). 8 màu phân loại theo đúng thứ tự
# của bảng màu đã kiểm định (dataviz reference palette, qua kiểm tra mù màu theo cặp kề);
# 13 thuật toán vượt 8 màu nên dùng mã hóa kết hợp: cùng họ chung một màu, phân biệt
# trong họ bằng kiểu nét. Thuật toán đề xuất (ED-QPSO): đỏ, nét đậm. DM-QPSO (Gong et al.
# 2024, đối thủ QPSO mới nhất) dùng ô tím riêng thay vì nét thứ tư của họ QPSO, để dễ
# phân biệt. Thuật toán chưa có trong bảng (ví dụ các cấu hình ablation): xám, gạch chấm.
_BLUE, _ORANGE, _AQUA, _YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
_MAGENTA, _GREEN, _VIOLET, _RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
_DOTTED = (0, (1, 1.5))
STYLE = {
    "ed_qpso": (_RED, "-"),
    "dm_qpso": (_VIOLET, "-"),
    "qpso": (_BLUE, "-"), "aqpso": (_BLUE, "--"), "gqpso": (_BLUE, _DOTTED),
    "pso": (_ORANGE, "-"), "clpso": (_ORANGE, "--"), "dms_pso": (_ORANGE, _DOTTED),
    "gwo": (_AQUA, "-"), "ga": (_YELLOW, "-"), "cmaes": (_MAGENTA, "-"),
    "de": (_GREEN, "-"), "lshade": (_GREEN, "--"),
}
_TEXT, _TEXT2, _GRID = "#191919", "#666666", "#e6e6e6"


def _order(algos, proposed):
    """Thứ tự chú giải cố định: đề xuất trước, rồi theo bảng STYLE (nhóm theo họ)."""
    known = [a for a in STYLE if a in algos and a != proposed]
    rest = sorted(a for a in algos if a not in STYLE and a != proposed)
    return ([proposed] if proposed in algos else []) + known + rest


def _axes_style(ax):
    ax.grid(color=_GRID, lw=0.8, ls="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b3b3b3")
    ax.tick_params(colors=_TEXT2, labelcolor=_TEXT2)


def plot_convergence(df: pd.DataFrame, fid: int, path: Path, proposed: str | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d_all = df[df["fid"] == fid]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for algo in _order(set(d_all["algo"]), proposed):
        d = d_all[d_all["algo"] == algo]
        curves = np.maximum(np.array(d["curve"].tolist(), dtype=float), C.ERROR_ZERO_THRESHOLD)
        x = 100.0 * np.array(d["checkpoints"].iloc[0]) / d["checkpoints"].iloc[0][-1]
        q1, med, q3 = np.percentile(np.log10(curves), [25, 50, 75], axis=0)
        color, dash = STYLE.get(algo, ("#8c8c8c", "-."))
        is_prop = algo == proposed
        ax.plot(x, med, color=color, ls=dash, lw=2.6 if is_prop else 1.6,
                label=algo + (" (đề xuất)" if is_prop else ""), zorder=3 if is_prop else 2)
        if is_prop:  # chỉ vẽ vùng Q1-Q3 của thuật toán đề xuất để biểu đồ không rối
            ax.fill_between(x, q1, q3, color=color, alpha=0.15, lw=0, zorder=1)
    ax.set_xlabel("FES đã dùng (% ngân sách)", color=_TEXT)
    ax.set_ylabel("log10(sai số), trung vị các lần chạy", color=_TEXT)
    band = f"; vùng tô: Q1-Q3 của {proposed}" if proposed in set(d_all["algo"]) else ""
    ax.set_title(f"F{fid}: đường hội tụ{band}", color=_TEXT, fontsize=11)
    _axes_style(ax)
    ax.legend(fontsize=8, ncol=1, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              labelcolor=_TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_box(df: pd.DataFrame, fid: int, path: Path, proposed: str | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df[df["fid"] == fid]
    order = d.groupby("algo")["error"].median().sort_values().index.tolist()
    data = [np.log10(np.maximum(d[d["algo"] == a]["error"], C.ERROR_ZERO_THRESHOLD)) for a in order]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    box = ax.boxplot(data, tick_labels=order, patch_artist=True, widths=0.6,
                     medianprops={"color": _TEXT, "lw": 1.4},
                     flierprops={"marker": "o", "markersize": 3, "markerfacecolor": "#8c8c8c",
                                 "markeredgecolor": "none"})
    for patch, algo in zip(box["boxes"], order):
        patch.set_facecolor(_RED if algo == proposed else "#d9d9d9")
        patch.set_edgecolor("#8c8c8c")
    ax.set_ylabel("log10(sai số cuối)", color=_TEXT)
    note = f" ({proposed}: tô đỏ)" if proposed in order else ""
    ax.set_title(f"F{fid}: phân bố sai số cuối qua các lần chạy{note}", color=_TEXT, fontsize=11)
    ax.tick_params(axis="x", rotation=45)
    _axes_style(ax)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fmt(x: float) -> str:
    return f"{x:.2E}"


def _md(frame) -> str:
    """Bảng markdown đơn giản (tránh phụ thuộc gói tabulate)."""
    frame = frame.to_frame() if isinstance(frame, pd.Series) else frame
    head = [str(frame.index.name or "")] + [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for idx, row in frame.iterrows():
        cells = [str(idx)] + [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Thống kê và biểu đồ từ kết quả thực nghiệm.")
    ap.add_argument("--suite", required=True, choices=sorted(C.SUITES))
    ap.add_argument("--dim", required=True, type=int)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--proposed", default=C.PROPOSED_ALGO)
    ap.add_argument("--exclude", nargs="*", default=["random_search"])
    ap.add_argument("--plot-funcs", type=int, nargs="*")
    args = ap.parse_args(argv)

    out = args.out or Path("report") / f"{args.suite}_D{args.dim}"
    out.mkdir(parents=True, exist_ok=True)
    df = load_results(args.results, args.suite, args.dim)
    df = df[~df["algo"].isin(args.exclude)]
    paired = common_runs(df)
    n_runs = paired.groupby("fid")["run"].nunique()
    print(f"{df['algo'].nunique()} thuật toán, {df['fid'].nunique()} hàm; "
          f"số lần chạy chung mỗi hàm: {n_runs.min()}-{n_runs.max()}")

    stats = descriptive(paired)
    stats.to_csv(out / "stats.csv", index=False)
    table = stats.assign(cell=stats["mean"].map(_fmt) + " (" + stats["std"].map(_fmt) + ")")
    wide = table.pivot(index="fid", columns="algo", values="cell")
    (out / "stats_mean_std.md").write_text(
        f"Mean (Std) của sai số, {args.suite} D={args.dim}, {n_runs.min()} lần chạy mỗi hàm\n\n"
        + _md(wide) + "\n", encoding="utf-8")

    if args.proposed in df["algo"].unique():
        w = wilcoxon_table(paired, args.proposed)
        w.to_csv(out / "wilcoxon.csv", index=False)
        summary = w.groupby("vs")["result"].value_counts().unstack(fill_value=0)
        summary = summary.reindex(columns=["+", "=", "-"], fill_value=0)
        (out / "wilcoxon_summary.md").write_text(
            f"{args.proposed} so với từng thuật toán (Wilcoxon signed-rank, α = 0.05): "
            "+ tốt hơn, = tương đương, - kém hơn\n\n" + _md(summary) + "\n",
            encoding="utf-8")

    mean_rank, stat, p = friedman(paired)
    (out / "friedman.md").write_text(
        f"Friedman: chi2 = {stat:.3f}, p = {p:.3g} ({len(n_runs)} hàm)\n\n"
        + _md(mean_rank.rename("hạng trung bình")) + "\n", encoding="utf-8")

    cpu = df.groupby("algo")["cpu_time_s"].agg(["mean", "sum"]).rename(
        columns={"mean": "cpu_s_per_run", "sum": "cpu_s_total"})
    cpu["cpu_s_per_30_runs_per_func"] = cpu["cpu_s_per_run"] * C.N_RUNS
    cpu.sort_values("cpu_s_per_run").to_csv(out / "cpu_time.csv")

    for fid in args.plot_funcs or []:
        if fid in paired["fid"].unique():
            plot_convergence(paired, fid, out / f"convergence_F{fid}.png", args.proposed)
            plot_box(paired, fid, out / f"boxplot_F{fid}.png", args.proposed)

    print(f"đã ghi kết quả vào {out}/")
    print(mean_rank.rename("mean rank").to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
