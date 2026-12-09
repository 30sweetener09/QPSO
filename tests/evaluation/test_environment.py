
import platform

import numpy as np

from evaluation.results.environment import collect_environment_metadata


def test_environment_metadata_contains_required_fields():
    metadata = collect_environment_metadata()

    required_fields = {
        "python_version",
        "python_implementation",
        "numpy_version",
        "os",
        "os_release",
        "machine",
        "processor",
        "python_executable",
    }

    assert required_fields.issubset(metadata.keys())


def test_environment_metadata_matches_runtime():
    metadata = collect_environment_metadata()

    assert metadata["python_version"] == platform.python_version()
    assert metadata["numpy_version"] == np.__version__
    assert metadata["os"] == platform.system()
