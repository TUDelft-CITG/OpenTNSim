"""get_water_depth_at_simulation_time."""
import datetime

import numpy as np
import pytest

from opentnsim.environment.mixins.hydrodynamics import HydrodynamicDataManager
from helpers import load


def ts(hour, minute=0):
    """Simulation time (seconds) as the method expects it (local naive datetime)."""
    return datetime.datetime(2020, 1, 1, hour, minute).timestamp()


def _local_times():
    """Hydrodynamic timestamps expressed in the same local-naive convention
    used by get_water_depth_at_simulation_time (datetime.fromtimestamp)."""
    return np.array(
        [np.datetime64(datetime.datetime(2020, 1, 1, h), "ns") for h in range(6)]
    )


class TestWaterDepthAtSimulationTime:
    @pytest.fixture
    def m(self, ds):
        ds = ds.assign_coords(TIME=_local_times())
        mgr = load(HydrodynamicDataManager(), ds)
        mgr.station_cache = {"node_a": "A", "node_b": "B"}
        return mgr

    def test_unknown_node_returns_nans(self, m):
        out = m.get_water_depth_at_simulation_time("nope", ts(1))
        assert len(out) == 3 and all(np.isnan(out))

    def test_exact_timestamp(self, m):
        mbl, wl, depth = m.get_water_depth_at_simulation_time("node_a", ts(2))
        assert (mbl, wl, depth) == (10.0, 2.0, -8.0)

    def test_other_station(self, m):
        mbl, wl, depth = m.get_water_depth_at_simulation_time("node_b", ts(3))
        assert (mbl, wl, depth) == (20.0, 13.0, -7.0)

    @pytest.mark.parametrize("hour,minute,idx", [
        (2, 10, 2),   # closer to previous
        (2, 40, 3),   # closer to next
        (2, 30, 2),   # tie -> earlier timestamp (same rule as utils.get_nearest_time_index)
    ])
    def test_nearest_timestamp(self, m, hour, minute, idx):
        _, wl, _ = m.get_water_depth_at_simulation_time("node_a", ts(hour, minute))
        assert wl == float(idx)

    def test_before_first_timestamp(self, m):
        _, wl, _ = m.get_water_depth_at_simulation_time(
            "node_a", datetime.datetime(2019, 12, 31).timestamp())
        assert wl == 0.0

    def test_after_last_timestamp(self, m):
        _, wl, _ = m.get_water_depth_at_simulation_time(
            "node_a", datetime.datetime(2020, 1, 2).timestamp())
        assert wl == 5.0

    def test_no_timestamps_raises(self, m):
        m.hydrodynamic_data = None
        with pytest.raises(ValueError, match="No hydrodynamic timestamps"):
            m.get_water_depth_at_simulation_time("node_a", ts(1))