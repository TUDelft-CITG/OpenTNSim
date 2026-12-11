"""Manager behaviour that changed when the interpolation / nearest-time code moved to utils."""
import numpy as np
import pytest

from helpers import TIMES


@pytest.fixture
def dict_manager(empty_manager):
    """Manager holding plain arrays instead of an xarray Dataset."""
    empty_manager.hydrodynamic_data = {
        "TIME": TIMES,
        "STATION": np.array(["A", "B"]),
        "Water level": np.array([np.arange(6.0), 10 + np.arange(6.0)]),
    }
    return empty_manager


class TestUnknownStation:
    @pytest.mark.parametrize("call", [
        lambda m: m._get_hydrodynamic_data_value("2020-01-01T01:00", "Z", "Water level"),
        lambda m: m._get_hydrodynamic_data_series("2020-01-01T01:00", "Z", "Water level"),
        lambda m: m._get_interpolated_hydrodynamic_series(np.array([TIMES[1]]), "Z", "Water level"),
    ])
    def test_raises_key_error(self, manager, call):
        with pytest.raises(KeyError, match="not found in hydrodynamic data"):
            call(manager)


class TestInterpolatedSeriesOptions:
    def test_extrapolation_allowed(self, manager):
        out = manager._get_interpolated_hydrodynamic_series(
            np.array(["2021-01-01"], dtype="datetime64[ns]"), "A", "Water level",
            allow_extrapolation=True)
        np.testing.assert_allclose(out, [5.0])

    def test_scalar_input_gives_one_dimensional_array(self, manager):
        out = manager._get_interpolated_hydrodynamic_series(
            np.datetime64("2020-01-01T01:30"), "A", "Water level")
        assert out.shape == (1,)

    def test_value_is_a_scalar(self, manager):
        value = manager._get_hydrodynamic_data_value("2020-01-01T01:30", "A", "Water level")
        assert np.ndim(value) == 0


class TestDictLikeData:
    def test_value(self, dict_manager):
        assert dict_manager._get_hydrodynamic_data_value(
            "2020-01-01T01:30", "A", "Water level") == pytest.approx(1.5)

    def test_series_from_time(self, dict_manager):
        np.testing.assert_array_equal(
            dict_manager._get_hydrodynamic_data_series("2020-01-01T02:20", "B", "Water level"),
            [12.0, 13.0, 14.0, 15.0])

    def test_interpolated_series(self, dict_manager):
        out = dict_manager._get_interpolated_hydrodynamic_series(
            np.array(["2020-01-01T01:30"], dtype="datetime64[ns]"), "B", "Water level")
        np.testing.assert_allclose(out, [11.5])
