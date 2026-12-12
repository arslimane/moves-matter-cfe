import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
for p in (HERE, os.path.join(ROOT, "CounterFactualExplanations_clean")):
    if p not in sys.path:
        sys.path.insert(0, p)

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def diabetes_tree():
    from generic_task import GenericTask
    return GenericTask("diabetes", "tree", n_factuals=5)


@pytest.fixture(scope="session")
def german_tree():
    from generic_task import GenericTask
    return GenericTask("german", "tree", n_factuals=5)


@pytest.fixture(scope="session")
def compass_tree():
    from bridge import MaceTask
    return MaceTask("compass", "tree", n_factuals=5)
