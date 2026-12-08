import pytest

from opentnsim.environment.mixins.hydrodynamics import HydrodynamicDataManager
from helpers import load, make_dataset


@pytest.fixture(autouse=True)
def reset_singleton():
    """The manager is a singleton: reset it so tests don't leak state."""
    HydrodynamicDataManager._instance = None
    yield
    HydrodynamicDataManager._instance = None


@pytest.fixture
def ds():
    return make_dataset()


@pytest.fixture
def manager(ds):
    return load(HydrodynamicDataManager(), ds)


@pytest.fixture
def empty_manager():
    return HydrodynamicDataManager()
