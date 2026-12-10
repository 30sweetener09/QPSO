"""GQPSO (GAQPSO): QPSO với điểm hút cục bộ phân phối Gauss.

Nguồn: J. Sun, W. Fang, V. Palade, X. Wu, W. Xu (2011). Quantum-behaved particle swarm
optimization with Gaussian distributed local attractor point. Applied Mathematics and
Computation 218: 3763-3775.
- Điểm hút mới np ~ N(p, |C - P_i|), với p là điểm hút của QPSO gốc (Eq. 15).
- Vị trí: X = np ± α|C - X| ln(1/u) (Eq. 16). Mọi phần khác giống QPSO gốc, kể cả α
  giảm tuyến tính 1.0 -> 0.5 (bài báo dẫn [37] khuyến nghị cách này).
"""
import numpy as np

from evobench import register
from evobench.algorithms.qpso import QPSO


@register("gqpso")
class GQPSO(QPSO):
    def attractor(self, swarm, rng):
        p = super().attractor(swarm, rng)
        return rng.normal(p, np.abs(swarm.C - swarm.P))
