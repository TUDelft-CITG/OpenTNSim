"""Time array, time slices and nearest-time index."""
import numpy as np
import pytest

from opentnsim.environment.mixins.hydrodynamics import HydrodynamicDataManager
from helpers import TIMES


class TestTimeArray:
    def test_empty_without_data(self, empty_manager):
        out = empty_manager.get_time_array()
        assert out.size == 0 and out.dtype == np.int64

    def test_int_nanoseconds(self, manager):
        out = manager.get_time_array()
        assert out.dtype == np.int64
        np.testing.assert_array_equal(out, TIMES.astype(np.int64))

    def test_is_cached(self, manager):
        assert manager.get_time_array() is manager.get_time_array()

    def test_dict_like_data(self):
        m = HydrodynamicDataManager()
        m.hydrodynamic_data = {"TIME": TIMES}
        np.testing.assert_array_equal(m.get_time_array(), TIMES.astype(np.int64))

    def test_time_slice(self, manager):
        out = manager.get_time_slice(1, 3)
        assert out.dtype == np.dtype("datetime64[ns]")
        np.testing.assert_array_equal(out, TIMES[1:3])


class TestTimeIndex:
    def test_no_data(self, empty_manager):
        assert empty_manager._get_time_index_of_hydrodynamic_data("2020-01-01") is None

    @pytest.mark.parametrize("t,expected", [
        ("2020-01-01T00:00", 0),
        ("2020-01-01T02:20", 2),
        ("2020-01-01T02:40", 3),
        ("2019-12-31T00:00", 0),   # before range
        ("2020-02-01T00:00", 5),   # after range
    ])
    def test_nearest(self, manager, t, expected):
        assert manager._get_time_index_of_hydrodynamic_data(t) == expected