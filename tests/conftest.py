import importlib.metadata

import pytest

pytest_plugins = ["pytester"]


def _installed() -> bool:
    eps = importlib.metadata.entry_points(group="pytest11")
    return any(ep.value == "llm_eval_gate.plugin" for ep in eps)


@pytest.fixture
def plugin_args() -> list[str]:
    """Load the plugin by hand when the package is not installed (running from a checkout)."""
    return [] if _installed() else ["-p", "llm_eval_gate.plugin"]
