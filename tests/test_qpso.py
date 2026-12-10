"""Kiểm tra QPSO gốc khớp với Sun et al. (2012) và các bước ghi đè được."""
import numpy as np
import pytest

from evobench import Problem
from evobench.algorithms.qpso import QPSO, Swarm
from evobench.benchmarks import get_function
from evobench.runner import run_single


class FakeProblem:
    def __init__(self, progress):
        self.progress = progress


def make_swarm(rng, n=6, d=4):
    X, P = rng.uniform(-10, 10, (n, d)), rng.uniform(-10, 10, (n, d))
    fP = rng.random(n)
    return Swarm(X=X, fX=fP.copy(), P=P, fP=fP, g=int(np.argmin(fP)),
                 improved=np.zeros(n, dtype=bool))


def test_alpha_decreases_linearly_from_1_to_0_5_over_fes():
    q, s = QPSO(), make_swarm(np.random.default_rng(0))
    assert q.alpha(s, FakeProblem(0.0)) == pytest.approx(1.0)
    assert q.alpha(s, FakeProblem(0.5)) == pytest.approx(0.75)
    assert q.alpha(s, FakeProblem(1.0)) == pytest.approx(0.5)


def test_fixed_alpha_when_start_equals_end():
    q, s = QPSO(alpha_start=0.75, alpha_end=0.75), make_swarm(np.random.default_rng(0))
    assert q.alpha(s, FakeProblem(0.3)) == pytest.approx(0.75)


def test_mbest_is_mean_of_pbests():
    s = make_swarm(np.random.default_rng(1))
    np.testing.assert_allclose(QPSO().mbest(s, None), s.P.mean(axis=0))


def test_attractor_lies_between_pbest_and_gbest():
    # Eq. (7): p nằm trong hình hộp có hai đỉnh đối diện là P_i và G.
    rng = np.random.default_rng(2)
    s = make_swarm(rng)
    p = QPSO().attractor(s, rng)
    assert np.all((p >= np.minimum(s.P, s.G)) & (p <= np.maximum(s.P, s.G)))


def test_sample_is_double_exponential_around_attractor():
    # Eq. (35) với p = 0, |X - C| = 1, α = 1: X = ±ln(1/u), nên |X| ~ Exp(1)
    # (trung bình 1) và hai dấu có xác suất bằng nhau.
    rng = np.random.default_rng(3)
    n, d = 2000, 50
    s = Swarm(X=np.ones((n, d)), fX=np.zeros(n), P=np.zeros((n, d)), fP=np.zeros(n), g=0,
              improved=np.zeros(n, dtype=bool), C=np.zeros(d))
    X = QPSO().sample(s, np.zeros((n, d)), 1.0, rng)
    assert np.all(np.isfinite(X))
    assert np.mean(np.abs(X)) == pytest.approx(1.0, abs=0.01)
    assert np.mean(X > 0) == pytest.approx(0.5, abs=0.01)


def test_pbest_never_worsens_and_gbest_is_best_pbest():
    class Checked(QPSO):
        def init_swarm(self, problem, rng):
            swarm = super().init_swarm(problem, rng)
            self.prev_fP = swarm.fP.copy()
            return swarm

        def after_update(self, swarm, problem, rng):
            assert np.all(swarm.fP <= self.prev_fP)
            assert swarm.g == int(np.argmin(swarm.fP))
            self.prev_fP = swarm.fP.copy()

    problem = Problem(get_function("toy", 2, 10), 4000)
    Checked().run(problem, np.random.default_rng(4))
    assert problem.exhausted


def test_subclass_hooks_are_called_once_per_iteration():
    calls = []

    class Traced(QPSO):
        def attractor(self, swarm, rng):
            calls.append(swarm.iteration)
            return super().attractor(swarm, rng)

    # 400 FES với 40 hạt = 1 lần khởi tạo + 9 vòng lặp.
    problem = Problem(get_function("toy", 1, 10), 400)
    Traced(pop_size=40).run(problem, np.random.default_rng(5))
    assert calls == list(range(9))


def test_solves_sphere_and_beats_random_search_on_rastrigin():
    sphere = run_single("qpso", "toy", 1, 10, run=0, max_fes=20_000)
    assert sphere["fes_to_target"] is not None, "QPSO phải đạt E < 1e-8 trên sphere 10 chiều"
    rastrigin = run_single("qpso", "toy", 2, 10, run=0, max_fes=20_000)
    random = run_single("random_search", "toy", 2, 10, run=0, max_fes=20_000)
    assert rastrigin["final_error"] < 100 < random["final_error"]


# --- ED-QPSO (thuật toán đề xuất) và DM-QPSO (Gong et al. 2024) -------------------
def test_ed_qpso_matches_ead_qpso_without_adaptive_alpha_bit_for_bit():
    # ED-QPSO chỉ là EAD-QPSO bỏ A: kết quả phải trùng cấu hình ablation "EAD-A".
    for fid, run in [(1, 0), (2, 4)]:
        ed = run_single("ed_qpso", "toy", fid, 10, run=run, max_fes=4_000)
        ead = run_single("ead_qpso", "toy", fid, 10, run=run, max_fes=4_000,
                         params={"adaptive_alpha": False})
        assert ed["final_error"] == ead["final_error"]
        assert ed["curve_error"] == ead["curve_error"]


def _dm_swarm(P, fX):
    P = np.asarray(P, dtype=float)
    X = P + 0.5
    return Swarm(X=X, fX=np.asarray(fX, dtype=float), P=P.copy(), fP=np.asarray(fX, float),
                 g=int(np.argmin(fX)), improved=np.zeros(len(P), bool))


def test_dm_qpso_moves_worst_onto_best_when_hamming_distances_are_equal():
    from evobench.algorithms.dm_qpso import DMQPSO
    rng = np.random.default_rng(0)
    # pbest khác nhau ở mọi tọa độ -> mean_H của mọi hạt = D -> count = 1 -> X_worst = X_best
    swarm = _dm_swarm(rng.uniform(-5, 5, (5, 3)), [3.0, 1.0, 9.0, 2.0, 4.0])
    before = swarm.X.copy()
    DMQPSO().after_update(swarm, FakeProblem(0.5), rng)
    assert np.array_equal(swarm.X[2], before[1]) and swarm.fX[2] == 1.0
    assert np.array_equal(np.delete(swarm.X, 2, axis=0), np.delete(before, 2, axis=0))


def test_dm_qpso_moves_min_hamming_particle_when_distances_differ():
    from evobench.algorithms.dm_qpso import DMQPSO
    # Hạt 0..2 có chung một số tọa độ -> 3 giá trị mean_H khác nhau -> X_minh = X_best.
    P = [[1.0, 2.0, 3.0], [1.0, 2.0, 7.0], [1.0, 5.0, 8.0], [4.0, 6.0, 9.0]]
    swarm = _dm_swarm(P, [5.0, 6.0, 7.0, 1.0])
    # mean_H: hạt0 = (1+2+3)/3 = 2, hạt1 = (1+2+3)/3 = 2, hạt2 = (2+2+3)/3, hạt3 = 3
    before = swarm.X.copy()
    DMQPSO().after_update(swarm, FakeProblem(0.5), np.random.default_rng(0))
    assert np.array_equal(swarm.X[0], before[3])          # argmin mean_H = hạt 0
    assert np.array_equal(swarm.X[2], before[2])          # hạt tệ nhất KHÔNG bị thay
