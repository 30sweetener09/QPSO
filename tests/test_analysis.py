"""Chạy thử toàn bộ chuỗi runner -> analysis trên bộ hàm toy."""
import pandas as pd

from evobench import analysis, runner, status


def test_runner_and_analysis_end_to_end(tmp_path):
    results, report = tmp_path / "results", tmp_path / "report"
    code = runner.main(["--algo", "qpso", "pso", "random_search", "--suite", "toy",
                        "--dims", "10", "--runs", "0", "1", "2", "3", "--out", str(results)])
    assert code == 0
    assert status.main(["--results", str(results)]) == 0
    code = analysis.main(["--suite", "toy", "--dim", "10", "--results", str(results),
                          "--out", str(report), "--proposed", "qpso", "--exclude",
                          "--plot-funcs", "1", "2"])
    assert code == 0
    for name in ("stats.csv", "stats_mean_std.md", "wilcoxon.csv", "wilcoxon_summary.md",
                 "friedman.md", "cpu_time.csv", "convergence_F1.png", "boxplot_F2.png"):
        assert (report / name).exists(), name

    stats = pd.read_csv(report / "stats.csv")
    assert set(stats["algo"]) == {"qpso", "pso", "random_search"}
    assert (stats["runs"] == 4).all()
    w = pd.read_csv(report / "wilcoxon.csv")
    assert set(w["vs"]) == {"pso", "random_search"} and set(w["result"]) <= {"+", "=", "-"}


def test_compare_pair_is_antisymmetric_even_when_medians_tie():
    import numpy as np

    from evobench.analysis import compare_pair
    rng = np.random.default_rng(0)
    # Trung vị bằng nhau (0) nhưng b có đuôi lớn hơn rõ: hai chiều phải ngược dấu.
    a = np.r_[np.zeros(20), rng.uniform(1, 2, 10)]
    b = np.r_[np.zeros(20), rng.uniform(5, 9, 10)]
    pa, sa = compare_pair(a, b)
    pb, sb = compare_pair(b, a)
    assert pa == pb < 0.05 and (sa, sb) == ("+", "-")
    assert compare_pair(a, a) == (1.0, "=")
