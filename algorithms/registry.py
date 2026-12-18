
from collections.abc import Iterable

from algorithms.base import Algorithm
from algorithms.pso import PSO
from algorithms.de import DE
from algorithms.qpso import QPSO
from algorithms.clpso import CLPSO
from algorithms.dms_pso import DMSPSO
from algorithms.gwo import GWO
from algorithms.dm_qpso import DMQPSO
from algorithms.ga_qpso import GAQPSO
from algorithms.lshade import LSHADE
from algorithms.shade import SHADE
from algorithms.scqpso import SCQPSO


class AlgorithmRegistry:
    """
    Central registry for optimization algorithms.

    Algorithms are registered by their algorithm_name and can be
    instantiated through AlgorithmRegistry.create().
    """

    _algorithms: dict[str, type[Algorithm]] = {}

    @classmethod
    def _normalize_name(cls, name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Algorithm name must be a non-empty string.")

        return name.strip().upper()

    @classmethod
    def register(
        cls,
        algorithm_class: type[Algorithm],
        *,
        name: str | None = None,
        replace: bool = False,
    ) -> None:
        if not isinstance(algorithm_class, type):
            raise TypeError("algorithm_class must be a class.")

        if not issubclass(algorithm_class, Algorithm):
            raise TypeError(
                "Registered algorithms must inherit from Algorithm."
            )

        algorithm_name = cls._normalize_name(
            name if name is not None else algorithm_class.algorithm_name
        )

        if algorithm_name in cls._algorithms and not replace:
            raise ValueError(
                f"Algorithm '{algorithm_name}' is already registered."
            )

        cls._algorithms[algorithm_name] = algorithm_class

    @classmethod
    def get(cls, name: str) -> type[Algorithm]:
        algorithm_name = cls._normalize_name(name)

        try:
            return cls._algorithms[algorithm_name]
        except KeyError:
            available = ", ".join(cls.names()) or "none"

            raise ValueError(
                f"Unknown algorithm '{algorithm_name}'. "
                f"Available algorithms: {available}."
            ) from None

    @classmethod
    def create(cls, name: str, **config) -> Algorithm:
        algorithm_class = cls.get(name)
        return algorithm_class(**config)

    @classmethod
    def names(cls) -> tuple[str, ...]:
        return tuple(sorted(cls._algorithms))

    @classmethod
    def is_registered(cls, name: str) -> bool:
        algorithm_name = cls._normalize_name(name)
        return algorithm_name in cls._algorithms


# Register built-in algorithms.
AlgorithmRegistry.register(algorithm_class=PSO)
AlgorithmRegistry.register(algorithm_class=DE)
AlgorithmRegistry.register(algorithm_class=QPSO)
AlgorithmRegistry.register(algorithm_class=CLPSO)
AlgorithmRegistry.register(algorithm_class=DMSPSO)
AlgorithmRegistry.register(algorithm_class=GWO)
AlgorithmRegistry.register(algorithm_class=DMQPSO)
AlgorithmRegistry.register(algorithm_class=GAQPSO)
AlgorithmRegistry.register(algorithm_class=LSHADE)
AlgorithmRegistry.register(algorithm_class=SHADE)
AlgorithmRegistry.register(algorithm_class=SCQPSO)