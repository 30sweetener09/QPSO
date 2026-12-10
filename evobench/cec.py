"""CEC2017 và CEC2022 viết lại bằng NumPy từ code C chính thức của ban tổ chức.

Nguồn đối chiếu (chỉ đọc văn bản, không chạy):
- third_party/cec2017/cec17_test_func.cpp và third_party/cec2017/input_data/
- third_party/cec2022/cec22_test_func.cpp và third_party/cec2022/input_data/
  (kho P-N-Suganthan/2022-SO-BO, file CEC2022.zip, thư mục C-Code).

Mỗi hàm dưới đây chép đúng thứ tự phép tính của bản C, kể cả các "lỗi" đã thành một
phần của bộ benchmark chính thức (mọi bài báo dùng code C đều chịu các lỗi này):

1. schaffer_F7_func đọc mảng toàn cục y thay vì z. Với hàm đơn (CEC2017 F6, CEC2022 F3)
   y là x - o CHƯA xoay, nên hàm thực chất không xoay. Trong hàm lai (CEC2017 F14, F20;
   CEC2022 F7), y là cả vectơ đã hoán vị, nên thành phần Schaffer dùng n_k phần tử ĐẦU
   của vectơ đó chứ không phải nhóm của nó.
2. step_rastrigin_func làm tròn y rồi gọi sr_func, mà sr_func ghi đè y, nên bước làm
   tròn mất tác dụng: CEC2017 F8 và CEC2022 F4 thực chất là Rastrigin xoay (co 5.12/100).
3. bi_rastrigin_func trong hàm lai (CEC2017 F13) lấy dấu từ n phần tử đầu của vectơ
   dịch chuyển của cả hàm.
4. Levy của CEC2017 dùng w = 1 + (z - 1)/4, nên tối ưu ở z = 1, tức x* = o + Mᵀ·1 chứ
   không phải o. Levy của CEC2022 dùng w = 1 + z/4 (tối ưu tại o).
5. Hàm 20 của CEC2017 nạp dữ liệu theo kiểu hàm tổng hợp (func_num < 20 sai), nhưng chỉ
   dùng hàng dịch chuyển đầu và ma trận đầu, nên kết quả như các hàm lai khác.

Các hàm nhận lô X dạng (n, D) và trả về (n,). Phép xoay: z_i = Σ_j M[i, j]·y_j (rotatefunc),
tức Z = Y·Mᵀ theo hàng.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import conventions as C

THIRD_PARTY = Path(__file__).resolve().parent.parent / "third_party"
DATA_DIRS = {"cec2017": THIRD_PARTY / "cec2017" / "input_data",
             "cec2022": THIRD_PARTY / "cec2022" / "input_data"}

INF = 1.0e99                                   # #define INF 1.0e99 trong code C
E = 2.7182818284590452353602874713526625
PI = 3.1415926535897932384626433832795029


# ---------------------------------------------------------------- biến đổi chung
def _sr(x, o, M, rate):
    """sr_func: dịch (nếu có o), nhân rate, xoay (nếu có M). Trả về (y, z) như hai mảng
    toàn cục của bản C: y = (x - o)·rate trước khi xoay, z = kết quả."""
    y = (x - o) if o is not None else x
    y = y * rate
    z = y @ M.T if M is not None else y
    return y, z


# ---------------------------------------------------------------- hàm cơ sở
# Chữ ký chung f(x, o=None, M=None): o=None tương ứng s_flag=0, M=None tương ứng r_flag=0.

def ellips(x, o=None, M=None):
    _, z = _sr(x, o, M, 1.0)
    n = z.shape[1]
    c = 10.0 ** (6.0 * np.arange(n) / (n - 1))
    return (z * z) @ c


def bent_cigar(x, o=None, M=None):
    _, z = _sr(x, o, M, 1.0)
    return z[:, 0] * z[:, 0] + 1e6 * np.sum(z[:, 1:] * z[:, 1:], axis=1)


def discus(x, o=None, M=None):
    _, z = _sr(x, o, M, 1.0)
    return 1e6 * z[:, 0] * z[:, 0] + np.sum(z[:, 1:] * z[:, 1:], axis=1)


def rosenbrock(x, o=None, M=None):
    _, z = _sr(x, o, M, 2.048 / 100.0)
    z = z + 1.0
    t1 = z[:, :-1] * z[:, :-1] - z[:, 1:]
    t2 = z[:, :-1] - 1.0
    return np.sum(100.0 * t1 * t1 + t2 * t2, axis=1)


def ackley(x, o=None, M=None):
    _, z = _sr(x, o, M, 1.0)
    n = z.shape[1]
    s1 = -0.2 * np.sqrt(np.sum(z * z, axis=1) / n)
    s2 = np.sum(np.cos(2.0 * PI * z), axis=1) / n
    return E - 20.0 * np.exp(s1) - np.exp(s2) + 20.0


def griewank(x, o=None, M=None):
    _, z = _sr(x, o, M, 600.0 / 100.0)
    s = np.sum(z * z, axis=1)
    p = np.prod(np.cos(z / np.sqrt(1.0 + np.arange(z.shape[1]))), axis=1)
    return 1.0 + s / 4000.0 - p


def rastrigin(x, o=None, M=None):
    _, z = _sr(x, o, M, 5.12 / 100.0)
    return np.sum(z * z - 10.0 * np.cos(2.0 * PI * z) + 10.0, axis=1)


def schwefel(x, o=None, M=None):
    _, z = _sr(x, o, M, 1000.0 / 100.0)
    n = z.shape[1]
    z = z + 4.209687462275036e+002
    with np.errstate(invalid="ignore"):
        a = 500.0 - np.fmod(z, 500)
        hi = -a * np.sin(np.sqrt(a)) + ((z - 500.0) / 100) ** 2 / n
        fa = np.fmod(np.abs(z), 500)
        lo = -(-500.0 + fa) * np.sin(np.sqrt(500.0 - fa)) + ((z + 500.0) / 100) ** 2 / n
        mid = -z * np.sin(np.sqrt(np.abs(z)))
    terms = np.where(z > 500, hi, np.where(z < -500, lo, mid))
    return np.sum(terms, axis=1) + 4.189828872724338e+002 * n


def grie_rosen(x, o=None, M=None):
    _, z = _sr(x, o, M, 5.0 / 100.0)
    z = z + 1.0
    zn = np.roll(z, -1, axis=1)               # cặp (i, i+1) và cặp cuối (n-1, 0)
    t1 = z * z - zn
    t2 = z - 1.0
    temp = 100.0 * t1 * t1 + t2 * t2
    return np.sum(temp * temp / 4000.0 - np.cos(temp) + 1.0, axis=1)


def escaffer6(x, o=None, M=None):
    _, z = _sr(x, o, M, 1.0)
    zn = np.roll(z, -1, axis=1)
    r = z * z + zn * zn
    t1 = np.sin(np.sqrt(r)) ** 2
    t2 = 1.0 + 0.001 * r
    return np.sum(0.5 + (t1 - 0.5) / (t2 * t2), axis=1)


def happycat(x, o=None, M=None):
    _, z = _sr(x, o, M, 5.0 / 100.0)
    n = z.shape[1]
    z = z - 1.0
    r2, sz = np.sum(z * z, axis=1), np.sum(z, axis=1)
    return np.abs(r2 - n) ** (2 * (1.0 / 8.0)) + (0.5 * r2 + sz) / n + 0.5


def hgbat(x, o=None, M=None):
    _, z = _sr(x, o, M, 5.0 / 100.0)
    n = z.shape[1]
    z = z - 1.0
    r2, sz = np.sum(z * z, axis=1), np.sum(z, axis=1)
    return np.abs(r2 ** 2.0 - sz ** 2.0) ** (2 * (1.0 / 4.0)) + (0.5 * r2 + sz) / n + 0.5


def schaffer_f7(x, o=None, M=None, y_global=None):
    """Đọc y toàn cục (lỗi 1 ở đầu module). y_global: vectơ hoán vị của hàm lai."""
    y, _ = _sr(x, o, M, 1.0)
    n = x.shape[1]
    if y_global is not None:
        y = y_global[:, :n]
    zz = np.sqrt(y[:, :-1] ** 2 + y[:, 1:] ** 2)
    t = np.sin(50.0 * zz ** 0.2)
    f = np.sum(zz ** 0.5 + zz ** 0.5 * t * t, axis=1)
    return f * f / (n - 1) / (n - 1)


def levy(x, o=None, M=None, w_offset=1.0):
    """w = 1 + (z - w_offset)/4: CEC2017 dùng w_offset = 1, CEC2022 dùng 0."""
    _, z = _sr(x, o, M, 1.0)
    w = 1.0 + (z - w_offset) / 4.0
    term1 = np.sin(PI * w[:, 0]) ** 2
    wl = w[:, -1]
    term3 = (wl - 1) ** 2 * (1 + np.sin(2 * PI * wl) ** 2)
    wi = w[:, :-1]
    s = np.sum((wi - 1) ** 2 * (1 + 10 * np.sin(PI * wi + 1) ** 2), axis=1)
    return term1 + s + term3


def zakharov(x, o=None, M=None):
    _, z = _sr(x, o, M, 1.0)
    s1 = np.sum(z * z, axis=1)
    s2 = np.sum(0.5 * np.arange(1, z.shape[1] + 1) * z, axis=1)
    return s1 + s2 ** 2 + s2 ** 4


_POW2 = 2.0 ** np.arange(1, 33)


def katsuura(x, o=None, M=None):
    _, z = _sr(x, o, M, 5.0 / 100.0)
    n = z.shape[1]
    t = z[:, :, None] * _POW2
    temp = np.sum(np.abs(t - np.floor(t + 0.5)) / _POW2, axis=2)
    f = np.prod((1.0 + np.arange(1, n + 1) * temp) ** (10.0 / n ** 1.2), axis=1)
    k = 10.0 / n / n
    return f * k - k


def weierstrass(x, o=None, M=None):
    _, z = _sr(x, o, M, 0.5 / 100.0)
    n = z.shape[1]
    j = np.arange(21)
    a, b = 0.5 ** j, 3.0 ** j
    s = np.sum(a * np.cos(2.0 * PI * b * (z[:, :, None] + 0.5)), axis=(1, 2))
    s2 = np.sum(a * np.cos(2.0 * PI * b * 0.5))
    return s - n * s2


def bi_rastrigin(x, o=None, M=None, sign_source=None):
    """Lunacek bi-Rastrigin. sign_source: vectơ lấy dấu (mặc định o); trong hàm lai
    bản C truyền vectơ dịch chuyển của cả hàm (lỗi 3)."""
    n = x.shape[1]
    mu0, d = 2.5, 1.0
    s = 1.0 - 1.0 / (2.0 * (n + 20.0) ** 0.5 - 8.2)
    mu1 = -((mu0 * mu0 - d) / s) ** 0.5
    y = (x - o) if o is not None else x
    y = y * (10.0 / 100.0)
    signs = (o if sign_source is None else sign_source)[:n]
    tmpx = np.where(signs < 0.0, -2 * y, 2 * y)
    z = tmpx
    tmpx = tmpx + mu0
    tmp1 = np.sum((tmpx - mu0) ** 2, axis=1)
    tmp2 = np.sum((tmpx - mu1) ** 2, axis=1) * s + d * n
    zc = z @ M.T if M is not None else z
    return np.minimum(tmp1, tmp2) + 10.0 * (n - np.sum(np.cos(2.0 * PI * zc), axis=1))


# ---------------------------------------------------------------- hàm lai, hàm tổng hợp
def _hybrid(x, o, M, S, parts, fracs):
    """hfXX: z = M(x - o), hoán vị y = z[S - 1], chia nhóm theo ceil(p·D), cộng các hàm."""
    _, z = _sr(x, o, M, 1.0)
    y = z[:, S - 1]
    n = x.shape[1]
    sizes = [math.ceil(p * n) for p in fracs[:-1]]
    sizes.append(n - sum(sizes))
    f = np.zeros(len(x))
    start = 0
    for func, size in zip(parts, sizes):
        seg = y[:, start:start + size]
        if func is schaffer_f7:
            f = f + schaffer_f7(seg, y_global=y)
        elif func is bi_rastrigin:
            f = f + bi_rastrigin(seg, sign_source=o)
        else:
            f = f + func(seg)
        start += size
    return f


def _cf_cal(x, O, delta, bias, fits):
    n = x.shape[1]
    W = []
    for i in range(len(fits)):
        w = np.sum((x - O[i]) ** 2, axis=1)
        with np.errstate(divide="ignore"):
            w = np.where(w != 0, (1.0 / w) ** 0.5 * np.exp(-w / 2.0 / n / delta[i] ** 2.0), INF)
        W.append(w)
    W = np.array(W)                              # (k, n)
    w_max = np.max(np.maximum(W, 0.0), axis=0)
    W = np.where(w_max == 0, 1.0, W)
    w_sum = np.sum(W, axis=0)
    F = np.array([fit + b for fit, b in zip(fits, bias)])
    return np.sum(W / w_sum * F, axis=0)


# Thành phần hàm tổng hợp: (hàm, có xoay?, hệ số nhân, số chia) -> fit = mult*fit/div.
_CF2017 = {
    21: ([(rosenbrock, 1, 1, 1), (ellips, 1, 10000, 1e10), (rastrigin, 1, 1, 1)],
         [10, 20, 30], [0, 100, 200]),
    22: ([(rastrigin, 1, 1, 1), (griewank, 1, 1000, 100), (schwefel, 1, 1, 1)],
         [10, 20, 30], [0, 100, 200]),
    23: ([(rosenbrock, 1, 1, 1), (ackley, 1, 1000, 100), (schwefel, 1, 1, 1), (rastrigin, 1, 1, 1)],
         [10, 20, 30, 40], [0, 100, 200, 300]),
    24: ([(ackley, 1, 1000, 100), (ellips, 1, 10000, 1e10), (griewank, 1, 1000, 100),
          (rastrigin, 1, 1, 1)], [10, 20, 30, 40], [0, 100, 200, 300]),
    25: ([(rastrigin, 1, 10000, 1e3), (happycat, 1, 1000, 1e3), (ackley, 1, 1000, 100),
          (discus, 1, 10000, 1e10), (rosenbrock, 1, 1, 1)], [10, 20, 30, 40, 50],
         [0, 100, 200, 300, 400]),
    26: ([(escaffer6, 1, 10000, 2e7), (schwefel, 1, 1, 1), (griewank, 1, 1000, 100),
          (rosenbrock, 1, 1, 1), (rastrigin, 1, 10000, 1e3)], [10, 20, 20, 30, 40],
         [0, 100, 200, 300, 400]),
    27: ([(hgbat, 1, 10000, 1000), (rastrigin, 1, 10000, 1e3), (schwefel, 1, 10000, 4e3),
          (bent_cigar, 1, 10000, 1e30), (ellips, 1, 10000, 1e10), (escaffer6, 1, 10000, 2e7)],
         [10, 20, 30, 40, 50, 60], [0, 100, 200, 300, 400, 500]),
    28: ([(ackley, 1, 1000, 100), (griewank, 1, 1000, 100), (discus, 1, 10000, 1e10),
          (rosenbrock, 1, 1, 1), (happycat, 1, 1000, 1e3), (escaffer6, 1, 10000, 2e7)],
         [10, 20, 30, 40, 50, 60], [0, 100, 200, 300, 400, 500]),
}
_CF2022 = {
    9: ([(rosenbrock, 1, 10000, 1e4), (ellips, 1, 10000, 1e10), (bent_cigar, 1, 10000, 1e30),
         (discus, 1, 10000, 1e10), (ellips, 0, 10000, 1e10)],
        [10, 20, 30, 40, 50], [0, 200, 300, 100, 400]),
    10: ([(schwefel, 0, 1, 1), (rastrigin, 1, 1, 1), (hgbat, 1, 1, 1)],
         [20, 10, 10], [0, 200, 100]),
    11: ([(escaffer6, 1, 10000, 2e7), (schwefel, 1, 1, 1), (griewank, 1, 1000, 100),
          (rosenbrock, 1, 1, 1), (rastrigin, 1, 10000, 1e3)], [20, 20, 30, 30, 20],
         [0, 200, 300, 400, 200]),
    12: ([(hgbat, 1, 10000, 1000), (rastrigin, 1, 10000, 1e3), (schwefel, 1, 10000, 4e3),
          (bent_cigar, 1, 10000, 1e30), (ellips, 1, 10000, 1e10), (escaffer6, 1, 10000, 2e7)],
         [10, 20, 30, 40, 50, 60], [0, 300, 500, 100, 400, 200]),
}

# Hàm lai: (danh sách hàm, tỷ lệ nhóm)
_HF2017 = {
    11: ([zakharov, rosenbrock, rastrigin], [0.2, 0.4, 0.4]),
    12: ([ellips, schwefel, bent_cigar], [0.3, 0.3, 0.4]),
    13: ([bent_cigar, rosenbrock, bi_rastrigin], [0.3, 0.3, 0.4]),
    14: ([ellips, ackley, schaffer_f7, rastrigin], [0.2, 0.2, 0.2, 0.4]),
    15: ([bent_cigar, hgbat, rastrigin, rosenbrock], [0.2, 0.2, 0.3, 0.3]),
    16: ([escaffer6, hgbat, rosenbrock, schwefel], [0.2, 0.2, 0.3, 0.3]),
    17: ([katsuura, ackley, grie_rosen, schwefel, rastrigin], [0.1, 0.2, 0.2, 0.2, 0.3]),
    18: ([ellips, ackley, rastrigin, hgbat, discus], [0.2, 0.2, 0.2, 0.2, 0.2]),
    19: ([bent_cigar, rastrigin, grie_rosen, weierstrass, escaffer6], [0.2, 0.2, 0.2, 0.2, 0.2]),
    20: ([hgbat, katsuura, ackley, rastrigin, schwefel, schaffer_f7], [0.1, 0.1, 0.2, 0.2, 0.2, 0.2]),
}
_HF2022 = {
    6: ([bent_cigar, hgbat, rastrigin], [0.4, 0.4, 0.2]),
    7: ([hgbat, katsuura, ackley, rastrigin, schwefel, schaffer_f7], [0.1, 0.2, 0.2, 0.2, 0.1, 0.2]),
    8: ([katsuura, happycat, grie_rosen, schwefel, ackley], [0.3, 0.2, 0.2, 0.1, 0.2]),
}

_SIMPLE2017 = {1: bent_cigar, 3: zakharov, 4: rosenbrock, 5: rastrigin, 6: schaffer_f7,
               7: bi_rastrigin, 8: rastrigin, 10: schwefel}
_SIMPLE2022 = {1: zakharov, 2: rosenbrock, 3: schaffer_f7, 4: rastrigin}

# Hàm tổng hợp 29, 30 của CEC2017: ba hàm lai làm thành phần.
_CF_HYBRID2017 = {29: (15, 16, 17), 30: (15, 18, 19)}


# ---------------------------------------------------------------- nạp dữ liệu
def _numbers(path: Path) -> list[list[float]]:
    return [[float(v) for v in line.split()] for line in path.read_text().splitlines() if line.strip()]


@lru_cache(maxsize=64)
def _load(suite: str, fid: int, dim: int):
    """Đọc dữ liệu giống hệt cách fscanf của bản C đọc (xem cec17_test_func.cpp)."""
    data = DATA_DIRS[suite]
    composite = fid >= 20 if suite == "cec2017" else fid >= 9
    cf_num = 10 if suite == "cec2017" else 12
    rows = _numbers(data / f"shift_data_{fid}.txt")
    if composite:   # mỗi thành phần: nx số đầu của một dòng
        O = np.array([r[:dim] for r in rows[:cf_num]])
    else:           # nx số đầu tiên của file
        O = np.array([v for r in rows for v in r][:dim])[None, :]
    flat = np.array([v for r in _numbers(data / f"M_{fid}_D{dim}.txt") for v in r])
    n_mat = min(len(flat) // (dim * dim), cf_num if composite else 1)
    M = flat[: n_mat * dim * dim].reshape(n_mat, dim, dim)
    S = None
    hybrid_range = range(11, 21) if suite == "cec2017" else range(6, 9)
    if fid in hybrid_range or (suite == "cec2017" and fid in (29, 30)):
        n_s = dim * (cf_num if fid in (29, 30) else 1)
        S = np.array([int(v) for r in _numbers(data / f"shuffle_data_{fid}_D{dim}.txt")
                      for v in r][:n_s]).reshape(-1, dim)
    for a in (O, M):
        a.setflags(write=False)
    return O, M, S


def _composition(x, O, M, spec):
    funcs, delta, bias = spec
    fits = []
    for i, (func, rot, mult, div) in enumerate(funcs):
        fit = func(x, O[i], M[i] if rot else None)
        fits.append(mult * fit / div)
    return _cf_cal(x, O, delta, bias, fits)


def raw_value(suite: str, fid: int, X: np.ndarray, data=None) -> np.ndarray:
    """f(X) - bias. `data` = (O, M, S) cho phép thay bộ dữ liệu (chỉ dùng để đối chiếu)."""
    X = np.asarray(X, dtype=np.float64)
    dim = X.shape[1]
    O, M, S = data if data is not None else _load(suite, fid, dim)
    if suite == "cec2017":
        if fid in _SIMPLE2017:
            return _SIMPLE2017[fid](X, O[0], M[0])
        if fid == 9:
            return levy(X, O[0], M[0], w_offset=1.0)
        if fid in _HF2017:
            parts, fracs = _HF2017[fid]
            return _hybrid(X, O[0], M[0], S[0], parts, fracs)
        if fid in _CF2017:
            return _composition(X, O, M, _CF2017[fid])
        if fid in _CF_HYBRID2017:
            fits = [_hybrid(X, O[i], M[i], S[i], *_HF2017[h])
                    for i, h in enumerate(_CF_HYBRID2017[fid])]
            return _cf_cal(X, O, [10, 30, 50], [0, 100, 200], fits)
    else:
        if fid in _SIMPLE2022:
            return _SIMPLE2022[fid](X, O[0], M[0])
        if fid == 5:
            return levy(X, O[0], M[0], w_offset=0.0)
        if fid in _HF2022:
            parts, fracs = _HF2022[fid]
            return _hybrid(X, O[0], M[0], S[0], parts, fracs)
        if fid in _CF2022:
            return _composition(X, O, M, _CF2022[fid])
    raise ValueError(f"{suite} F{fid} không có trong bản cài đặt")


class CECFunction:
    """Hàm CEC chính thức (bản NumPy). Gọi với X dạng (n, D), trả về (n,)."""

    def __init__(self, suite: str, fid: int, dim: int):
        C.validate(suite, fid, dim)
        self.suite, self.fid, self.dim = suite, fid, dim
        self.lb, self.ub = C.LOWER_BOUND, C.UPPER_BOUND
        self.f_opt = float(C.F_OPT[suite][fid])
        _load(suite, fid, dim)                    # báo lỗi thiếu dữ liệu ngay khi tạo

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return raw_value(self.suite, self.fid, X) + self.f_opt

    @property
    def x_opt(self) -> np.ndarray:
        """Nghiệm tối ưu (chỉ dùng để test, thuật toán không được biết)."""
        O, M, _ = _load(self.suite, self.fid, self.dim)
        if self.suite == "cec2017" and self.fid == 9:   # lỗi 4: z* = 1
            return O[0] + np.linalg.solve(M[0], np.ones(self.dim))
        return O[0].copy()
