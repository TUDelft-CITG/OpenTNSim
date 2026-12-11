"""Station lookups, water depth and slicing."""
import numpy as np
import pytest

from opentnsim.environment.mixins.hydrodynamics import HydrodynamicDataManager
from helpers import load, make_dataset


class TestGetStationData:
    def test_no_data_returns_empty_array(self, empty_manager):
        out = empty_manager.get_station_data("A", "Water level")
        assert isinstance(out, np.ndarray) and out.size == 0

    def test_cached_parameter(self, manager):
        np.testing.assert_array_equal(manager.get_station_data("B", "Water level"), 10 + np.arange(6.0))

    def test_cached_parameter_unknown_station(self, manager):
        with pytest.raises(KeyError, match="No hydrodynamic data cached"):
            manager.get_station_data("Z", "Water level")

    def test_cached_but_absent_variable_is_none(self, manager):
        assert manager.get_station_data("A", "Salinity") is None

    def test_fallback_for_uncached_parameter_xarray(self):
        ds = make_dataset({"Custom Var": (("STATION", "TIME"), np.full((2, 6), 7.0))})
        m = load(HydrodynamicDataManager(), ds)
        np.testing.assert_array_equal(m.get_station_data("A", "custom var"), np.full(6, 7.0))

    def test_fallback_unknown_station(self):
        ds = make_dataset({"Custom Var": (("STATION", "TIME"), np.zeros((2, 6)))})
        m = load(HydrodynamicDataManager(), ds)
        with pytest.raises(KeyError, match="not found in hydrodynamic data"):
            m.get_station_data("Z", "Custom Var")

    def test_fallback_dict_like_data(self):
        m = HydrodynamicDataManager()
        m.hydrodynamic_data = {
            "STATION": np.array(["A", "B"]),
            "Foo Bar": np.array([[1, 2], [3, 4]]),
        }
        m.cached_parameters = []
        np.testing.assert_array_equal(m.get_station_data("B", "foo bar"), [3, 4])

    def test_convenience_getters(self, manager):
        np.testing.assert_array_equal(manager.get_water_level("A"), np.arange(6.0))
        np.testing.assert_array_equal(manager.get_mbl("A"), np.full(6, 10.0))


class TestWaterDepthAndSlices:
    def test_water_depth(self, manager):
        np.testing.assert_allclose(
            manager.get_water_depth("A"),
            np.arange(6.0) - 10,
        )

    @pytest.mark.parametrize("start,end,expected", [
        (1, 3, [-9.0, -8.0]),
        (None, 2, [-10.0, -9.0]),
        (4, None, [-6.0, -5.0]),
    ])

    def test_water_depth_slicing(self, manager, start, end, expected):
        np.testing.assert_allclose(
            manager.get_water_depth("A", start, end),
            expected,
        )

    def test_time_slice_of_station_data(self, manager):
        np.testing.assert_allclose(
            manager.get_station_time_slice(
                "A", "Current velocity", 1, 4
            ),
            np.array([0.1, 0.2, 0.3]),
        )


class TestStationIndex:
    def test_found(self, manager):
        assert manager._get_station_index_of_hydrodynamic_data("A") == 0
        assert manager._get_station_index_of_hydrodynamic_data("B") == 1

    def test_returns_python_int(self, manager):
        assert isinstance(manager._get_station_index_of_hydrodynamic_data("B"), int)

    def test_not_found(self, manager):
        assert manager._get_station_index_of_hydrodynamic_data("Z") is None

    def test_no_data(self, empty_manager):
        assert empty_manager._get_station_index_of_hydrodynamic_data("A") is None

    def test_dict_like_data(self):
        m = HydrodynamicDataManager()
        m.hydrodynamic_data = {"STATION": ["A", "B"]}
        assert m._get_station_index_of_hydrodynamic_data("B") == 1
