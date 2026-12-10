"""Kiểm tra tự động cho MỌI thuật toán đã đăng ký. Thuật toán mới phải qua hết."""
import json

import pytest

from evobench import available_optimizers, get_optimizer
from evobench.runner import run_single

ALGOS = available_optimizers()
BUDGET = 3_000


@pytest.mark.parametrize("algo", ALGOS)
def test_params_are_json_serializable(algo):
    params = get_optimizer(algo).params
    assert json.loads(json.dumps(params)) == params


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("fid", [1, 2])
def test_uses_whole_budget_and_stays_in_bounds(algo, fid):
    # OutOfBoundsError hoặc lỗi bất kỳ trong run() sẽ làm test này thất bại.
    r = run_single(algo, "toy", fid, 10, run=0, max_fes=BUDGET)
    assert r["budget_ok"], "thuật toán dừng trước khi hết ngân sách"
    assert r["fes_used"] <= BUDGET


@pytest.mark.parametrize("algo", ALGOS)
def test_same_seed_gives_same_result(algo):
    a = run_single(algo, "toy", 2, 10, run=3, max_fes=BUDGET)
    b = run_single(algo, "toy", 2, 10, run=3, max_fes=BUDGET)
    assert a["final_error"] == b["final_error"], \
        "kết quả không lặp lại được: mọi số ngẫu nhiên phải lấy từ rng được truyền vào"
    assert a["curve_error"] == b["curve_error"]


def test_campaign_script_runs_exactly_the_main_algorithms():
    # scripts/campaign.sh và conventions.MAIN_ALGOS phải cùng một danh sách 13 thuật toán.
    import re
    from pathlib import Path

    from evobench import conventions as C
    script = (Path(__file__).resolve().parent.parent / "scripts" / "campaign.sh").read_text(encoding="utf-8")
    algos = re.search(r'^ALGOS="([^"]*)"', script, re.M).group(1).split()
    assert algos == list(C.MAIN_ALGOS)
    assert len(C.MAIN_ALGOS) == 13 and C.PROPOSED_ALGO in C.MAIN_ALGOS
    assert set(C.MAIN_ALGOS) <= set(ALGOS)
