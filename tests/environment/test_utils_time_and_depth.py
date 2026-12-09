"""utils: nearest time index, station lookup, water depth, depth-averaged velocity."""
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import xarray as xr

from opentnsim.environment.mixins.hydrodynamics import HydrodynamicDataManager
import opentnsim.environment.utils as utils
from helpers import TIMES


class TestGetNearestTimeIndex:
    @pytest.mark.parametrize("target,expected", [
        ("2020-01-01T00:00", 0),
        ("2020-01-01T02:00", 2),   # exact
        ("2020-01-01T02:20", 2),
        ("2020-01-01T02:40", 3),
        ("2019-12-31T00:00", 0),   # before range
        ("2021-01-01T00:00", 5),   # after range
        ("2020-01-01T02:30", 2),   # tie -> earlier (the manager's sim-time lookup picks the later one)
    ])
    def test_nearest(self, target, expected):
        assert utils.get_nearest_time_index(TIMES, target) == expected

    def test_accepts_datetime(self):
        assert utils.get_nearest_time_index(TIMES, datetime(2020, 1, 1, 3, 10)) == 3


class TestFindStation:
    def test_known_node(self, empty_manager):
        empty_manager.station_cache = {"n1": "A"}
        assert utils.find_station("n1") == "A"

    def test_unknown_node(self, empty_manager):
        assert utils.find_station("nope") is None


class TestGetWaterDepth:
    @pytest.fixture
    def mock(self, monkeypatch):
        m = MagicMock(return_value=(10.0, 12.0, 2.0))
        monkeypatch.setattr(HydrodynamicDataManager, "get_water_depth_at_simulation_time", m)
        return m

    @pytest.fixture
    def vessel(self):
        return SimpleNamespace(env=SimpleNamespace(now=100.0))

    def test_uses_simulation_time(self, mock, vessel):
        assert utils.get_water_depth(vessel, "n1") == (10.0, 12.0, 2.0)
        mock.assert_called_once_with("n1", 100.0)

    def test_adds_delay(self, mock, vessel):
        utils.get_water_depth(vessel, "n1", delay=60)
        mock.assert_called_once_with("n1", 160.0)


class TestDepthAveragedCurrentVelocity:
    """Water depth is 10 m (water level 0, nautical depth -10); one time step, station 'A'.

    Note: this function expects the data in (TIME, STATION) order."""

    @pytest.fixture
    def manager(self, empty_manager):
        empty_manager.hydrodynamic_data = xr.Dataset(
            {
                "Water level": (("TIME", "STATION"), [[0.0]]),
                "Nautical depth": (("TIME", "STATION"), [[-10.0]]),
            },
            coords={"TIME": TIMES[:1], "STATION": ["A"]},
        )
        return empty_manager

    @pytest.mark.parametrize("heights,velocities,depth,expected", [
        # boundary in the last layers -> weighted average over all layers
        ([0.5, 0.3, 0.2], [1.0, 2.0, 3.0], 9.0, 1.7),
        # boundary halfway through layer 1: last included layer gets half its weight
        ([0.4, 0.3, 0.2, 0.1], [1.0, 2.0, 3.0, 4.0], 5.5, 0.7 / 0.55),
        # interpolation depth exactly on the first layer boundary
        ([0.4, 0.3, 0.2, 0.1], [1.0, 2.0, 3.0, 4.0], 4.0, 1.0),
    ])
    def test_average(self, manager, heights, velocities, depth, expected):
        out = utils.get_depth_averaged_current_velocity(
            depth, TIMES[:1], np.array(heights), np.array([velocities]), 0)
        assert list(out) == pytest.approx([expected])
