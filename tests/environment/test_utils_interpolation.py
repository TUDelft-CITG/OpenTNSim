"""utils: interpolate_in_time, numeric get_nearest_time_index, simulation_time_to_datetime64,
build_station_data_cache."""
import datetime

import numpy as np
import pytest

import opentnsim.environment.utils as utils
from helpers import TIMES

SERIES = np.arange(6.0)


class TestInterpolateInTime:
    def test_single_timestamp_gives_a_scalar(self):
        out = utils.interpolate_in_time(TIMES, SERIES, np.datetime64("2020-01-01T01:30"))
        assert np.ndim(out) == 0
        assert out == pytest.approx(1.5)

    def test_array_of_timestamps(self):
        targets = np.array(["2020-01-01T01:30", "2020-01-01T03:30"], dtype="datetime64[ns]")
        np.testing.assert_allclose(utils.interpolate_in_time(TIMES, SERIES, targets), [1.5, 3.5])

    def test_list_and_string_input(self):
        assert utils.interpolate_in_time(TIMES, SERIES, "2020-01-01T04:30") == pytest.approx(4.5)
        out = utils.interpolate_in_time(TIMES, SERIES, ["2020-01-01T00:30", "2020-01-01T01:30"])
        np.testing.assert_allclose(out, [0.5, 1.5])

    @pytest.mark.parametrize("target", ["2019-12-31T23:00", "2020-01-01T06:00"])
    def test_outside_range_raises_by_default(self, target):
        with pytest.raises(ValueError, match="Extrapolating"):
            utils.interpolate_in_time(TIMES, SERIES, target)

    @pytest.mark.parametrize("target,expected", [("2019-12-31T23:00", 0.0), ("2020-01-01T06:00", 5.0)])
    def test_outside_range_is_clamped_when_allowed(self, target, expected):
        assert utils.interpolate_in_time(TIMES, SERIES, target, allow_extrapolation=True) == expected

    def test_boundaries_are_inside_the_range(self):
        out = utils.interpolate_in_time(TIMES, SERIES, TIMES[[0, -1]])
        np.testing.assert_allclose(out, [0.0, 5.0])


class TestNearestTimeIndexOnIntegerNanoseconds:
    @pytest.mark.parametrize("minutes,expected", [(0, 0), (130, 2), (160, 3), (150, 2), (-60, 0), (10_000, 5)])
    def test_nearest(self, minutes, expected):
        times_ns = TIMES.astype(np.int64)
        target = times_ns[0] + np.int64(minutes) * 60 * 10**9
        assert utils.get_nearest_time_index(times_ns, target) == expected


class TestSimulationTimeToDatetime64:
    def test_roundtrip_with_local_time(self):
        local = datetime.datetime(2020, 1, 1, 2, 10, 30)
        out = utils.simulation_time_to_datetime64(local.timestamp())
        assert out == np.datetime64(local, "ns")
        assert out.dtype == np.dtype("datetime64[ns]")


class TestBuildStationDataCache:
    def test_structure(self, ds):
        cache = utils.build_station_data_cache(ds)
        assert set(cache) == {"A", "B"}
        assert list(cache["A"]) == utils.ACCEPTED_HYDRODYNAMIC_VARIABLES

    def test_values(self, ds):
        cache = utils.build_station_data_cache(ds)
        np.testing.assert_array_equal(cache["B"]["Water level"], 10 + np.arange(6.0))
        np.testing.assert_array_equal(cache["A"]["Nautical depth"], np.full(6, 10.0))

    def test_absent_variables_are_none(self, ds):
        cache = utils.build_station_data_cache(ds)
        assert cache["A"]["Salinity"] is None and cache["B"]["Temperature"] is None

    def test_custom_variables(self, ds):
        cache = utils.build_station_data_cache(ds, variables=["Water level"])
        assert list(cache["A"]) == ["Water level"]
