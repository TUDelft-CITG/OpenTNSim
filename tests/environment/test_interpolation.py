"""Interpolated values and series."""
import numpy as np
import pytest

from helpers import T0


class TestInterpolatedValue:
    def test_no_data_is_nan(self, empty_manager):
        assert np.isnan(empty_manager._get_hydrodynamic_data_value("2020-01-01", "A", "Water level"))

    def test_exact_timestamp(self, manager):
        assert manager._get_hydrodynamic_data_value("2020-01-01T02:00", "A", "Water level") == pytest.approx(2.0)

    def test_linear_interpolation(self, manager):
        v = manager._get_hydrodynamic_data_value("2020-01-01T01:30", "A", "Water level")
        assert v == pytest.approx(1.5)

    def test_other_station_and_property(self, manager):
        v = manager._get_hydrodynamic_data_value("2020-01-01T01:30", "B", "Current velocity")
        assert v == pytest.approx(0.3)

    def test_clamps_outside_range(self, manager):
        # np.interp clamps to the end values
        assert manager._get_hydrodynamic_data_value("2021-01-01", "A", "Water level") == pytest.approx(5.0)


class TestSeriesFromTime:
    def test_no_data(self, empty_manager):
        assert empty_manager._get_hydrodynamic_data_series("2020-01-01", "A", "Water level").size == 0

    def test_series_from_nearest_index(self, manager):
        out = manager._get_hydrodynamic_data_series("2020-01-01T02:20", "A", "Water level")
        np.testing.assert_array_equal(out, [2.0, 3.0, 4.0, 5.0])

    def test_returns_copy(self, manager):
        out = manager._get_hydrodynamic_data_series("2020-01-01T00:00", "A", "Water level")
        out[:] = -999
        np.testing.assert_array_equal(manager.hydrodynamic_data["Water level"][0].values, np.arange(6.0))


class TestInterpolatedSeries:
    def test_no_data(self, empty_manager):
        assert empty_manager._get_interpolated_hydrodynamic_series(
            np.array([T0]), "A", "Water level").size == 0

    def test_array_input(self, manager):
        targets = np.array(["2020-01-01T01:30", "2020-01-01T02:30"], dtype="datetime64[ns]")
        np.testing.assert_allclose(
            manager._get_interpolated_hydrodynamic_series(targets, "A", "Water level"), [1.5, 2.5])

    def test_list_input(self, manager):
        targets = [np.datetime64("2020-01-01T01:30"), np.datetime64("2020-01-01T03:30")]
        np.testing.assert_allclose(
            manager._get_interpolated_hydrodynamic_series(targets, "A", "Water level"), [1.5, 3.5])

    def test_scalar_input(self, manager):
        out = manager._get_interpolated_hydrodynamic_series(
            np.datetime64("2020-01-01T04:30"), "A", "Water level")
        np.testing.assert_allclose(out, [4.5])

    @pytest.mark.parametrize("t", ["2019-12-31T23:00", "2020-01-01T06:00"])
    def test_outside_range_raises(self, manager, t):
        with pytest.raises(ValueError, match="Extrapolating"):
            manager._get_interpolated_hydrodynamic_series(
                np.array([t], dtype="datetime64[ns]"), "A", "Water level")