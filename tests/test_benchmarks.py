"""Kiểm tra bộ hàm CEC (bản NumPy evobench/cec.py).

- f(x*) = f* cho đủ 29 hàm CEC2017 × 4 D và 12 hàm CEC2022 × 2 D.
- Đánh giá cả lô cho cùng kết quả như đánh giá từng điểm.
- Đối chiếu với opfunu trên CÙNG dữ liệu ở các hàm mà opfunu cài đúng công thức
  (CEC2017 F1, F4, F10; CEC2022 F2): kiểm tra phép dịch, co giãn, xoay và cách đọc dữ liệu.
- Phần khung hàm lai / hàm tổng hợp: đối chiếu với opfunu sau khi bắt chước đúng các sai
  khác công thức đã biết của opfunu (Schwefel / Rastrigin không co giãn).
"""
import numpy as np
import pytest

from evobench import cec
from evobench import conventions as C
from evobench.benchmarks import get_function

CASES = [(s, fid, d) for s in ("cec2017", "cec2022")
         for d in C.SUITES[s].dims for fid in C.SUITES[s].funcs]


@pytest.mark.parametrize("suite,fid,dim", CASES)
def test_optimum_value(suite, fid, dim):
    f = get_function(suite, fid, dim)
    x_opt = f.x_opt
    assert x_opt.shape == (dim,)
    assert np.all((x_opt >= f.lb) & (x_opt <= f.ub))
    assert f(x_opt[None, :])[0] - f.f_opt == pytest.approx(0.0, abs=1e-8)
    assert f.f_opt == C.F_OPT[suite][fid]


@pytest.mark.parametrize("suite,dim", [("cec2017", 10), ("cec2017", 30), ("cec2022", 20)])
def test_values_above_optimum_and_batch_consistent(suite, dim):
    rng = np.random.default_rng(0)
    for fid in C.SUITES[suite].funcs:
        f = get_function(suite, fid, dim)
        X = rng.uniform(f.lb, f.ub, (16, dim))
        batch = f(X)
        assert batch.shape == (16,) and np.all(np.isfinite(batch))
        assert np.all(batch >= f.f_opt), (suite, fid)
        single = np.array([f(x[None, :])[0] for x in X])
        np.testing.assert_allclose(batch, single, rtol=1e-12)


def _opfunu_data(suite, fid, d):
    pytest.importorskip("opfunu")
    from evobench.benchmarks import _OpfunuFunction
    p = _OpfunuFunction(suite, fid, d)._f
    O = np.atleast_2d(np.asarray(p.f_shift, dtype=float))[:, :d]
    M = np.asarray(p.f_matrix, dtype=float).reshape(-1, d, d)
    S = getattr(p, "f_shuffle", None)
    S = None if S is None else np.asarray(S, dtype=int).reshape(-1, d) + 1  # opfunu: 0-based
    return p, (O, M, S)


@pytest.mark.parametrize("suite,fid", [("cec2017", 1), ("cec2017", 4), ("cec2017", 10),
                                       ("cec2022", 2)])
@pytest.mark.parametrize("dim", [10, 20])
def test_matches_opfunu_where_formula_agrees(suite, fid, dim):
    if dim not in C.SUITES[suite].dims and suite == "cec2017":
        dim = 30
    p, data = _opfunu_data(suite, fid, dim)
    X = np.random.default_rng(1).uniform(-100, 100, (20, dim))
    expected = np.array([p.evaluate(x) for x in X]) - p.f_global
    np.testing.assert_allclose(cec.raw_value(suite, fid, X, data=data), expected, rtol=1e-10)


def _rastrigin_noscale(x, o=None, M=None):
    y = (x - o) if o is not None else x
    z = y @ M.T if M is not None else y
    return np.sum(z * z - 10.0 * np.cos(2.0 * np.pi * z) + 10.0, axis=1)


def _schwefel_noscale(x, o=None, M=None):
    y = (x - o) if o is not None else x
    z = y @ M.T if M is not None else y
    return cec.schwefel(z / 10.0)


def test_hybrid_and_composition_machinery_match_opfunu():
    X = np.random.default_rng(2).uniform(-100, 100, (20, 10))
    p, (O, M, S) = _opfunu_data("cec2017", 12, 10)
    expected = np.array([p.evaluate(x) for x in X]) - p.f_global
    got = cec._hybrid(X, O[0], M[0], S[0], [cec.ellips, _schwefel_noscale, cec.bent_cigar],
                      [0.3, 0.3, 0.4])
    np.testing.assert_allclose(got, expected, rtol=1e-10)

    p, (O, M, _) = _opfunu_data("cec2017", 21, 10)
    expected = np.array([p.evaluate(x) for x in X]) - p.f_global
    spec = ([(cec.rosenbrock, 1, 1, 1), (cec.ellips, 1, 10000, 1e10),
             (_rastrigin_noscale, 1, 1, 1)], [10, 20, 30], [0, 100, 200])
    np.testing.assert_allclose(cec._composition(X, O, M, spec), expected, rtol=1e-10)


def test_basic_functions_match_opfunu_operators():
    """Hàm cơ sở (bỏ dịch/xoay, khử hệ số co giãn của bản C) so với cài đặt độc lập trong
    opfunu.utils.operator. Schaffer F7 so với công thức trong code C, vì bản opfunu sai."""
    pytest.importorskip("opfunu")
    from opfunu.utils import operator as op
    pairs = [(cec.ellips, 1.0, op.elliptic_func), (cec.bent_cigar, 1.0, op.bent_cigar_func),
             (cec.discus, 1.0, op.discus_func),
             (cec.rosenbrock, 2.048 / 100, lambda z: op.rosenbrock_func(z, shift=1.0)),
             (cec.ackley, 1.0, op.ackley_func), (cec.griewank, 6.0, op.griewank_func),
             (cec.rastrigin, 5.12 / 100, op.rastrigin_func),
             (cec.schwefel, 10.0, op.modified_schwefel_func),
             (cec.grie_rosen, 0.05, op.grie_rosen_cec_func),
             (cec.escaffer6, 1.0, op.expanded_schaffer_f6_func),
             (cec.happycat, 0.05, lambda z: op.happy_cat_func(z, shift=-1.0)),
             (cec.hgbat, 0.05, lambda z: op.hgbat_func(z, shift=-1.0)),
             (cec.katsuura, 0.05, op.katsuura_func), (cec.weierstrass, 0.005, op.weierstrass_func),
             (lambda x: cec.levy(x, w_offset=1.0), 1.0, lambda z: op.levy_func(z, shift=0.0)),
             (lambda x: cec.levy(x, w_offset=0.0), 1.0, lambda z: op.levy_func(z, shift=1.0))]
    Z = np.random.default_rng(5).normal(0, 3, (20, 10))
    for mine, rate, ref in pairs:
        expected = np.array([float(ref(z.copy())) for z in Z])
        np.testing.assert_allclose(mine(Z / rate), expected, rtol=1e-10)
    s = np.sqrt(Z[:, :-1] ** 2 + Z[:, 1:] ** 2)
    expected = (np.sum(np.sqrt(s) + np.sqrt(s) * np.sin(50 * s ** 0.2) ** 2, axis=1) / 9) ** 2
    np.testing.assert_allclose(cec.schaffer_f7(Z), expected, rtol=1e-12)


def test_known_quirks_of_official_code():
    """Các đặc điểm của code C gốc mà bản NumPy phải giữ (xem docstring cec.py)."""
    rng = np.random.default_rng(3)
    # CEC2017 F8 (Non-continuous Rastrigin) thực chất trùng Rastrigin xoay trên cùng dữ liệu.
    O, M, S = cec._load("cec2017", 8, 10)
    X = rng.uniform(-100, 100, (10, 10))
    np.testing.assert_allclose(cec.raw_value("cec2017", 8, X), cec.rastrigin(X, O[0], M[0]))
    # CEC2017 F6 (Schaffer F7) không phụ thuộc ma trận xoay (đọc y chưa xoay).
    np.testing.assert_allclose(cec.schaffer_f7(X, O[0], M[0]), cec.schaffer_f7(X, O[0], np.eye(10)))
    # CEC2017 F9 (Levy) không đạt tối ưu tại o.
    O9, _, _ = cec._load("cec2017", 9, 10)
    assert cec.raw_value("cec2017", 9, O9[:1]) > 1e-3
