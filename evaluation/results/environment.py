
from __future__ import annotations

import platform
import sys

import numpy as np


def collect_environment_metadata() -> dict[str, str]:
    """Collect execution environment information."""
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "numpy_version": np.__version__,
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_executable": sys.executable,
    }
