"""HydrodynamicData: populating the manager from a dataset."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import opentnsim.environment.mixins.hydrodynamics as config
from opentnsim.environment.mixins.hydrodynamics import HydrodynamicData, HydrodynamicDataManager
from opentnsim.core import SimpyObject

from helpers import TIMES, make_dataset


class TestHydrodynamicData:
    @pytest.fixture
    def patched(self, monkeypatch):
        """Replace SimpyObject init and the validation helpers with mocks."""
        def fake_init(self, *args, env=None, **kwargs):
            self.env = env
        monkeypatch.setattr(SimpyObject, "__init__", fake_init)

        mocks = SimpleNamespace(
            coords=MagicMock(), variables=MagicMock(), temporal=MagicMock(),
            precompute=MagicMock(), transpose=MagicMock(side_effect=lambda d: d),
        )
        monkeypatch.setattr(config, "check_hydrodynamic_data_coordinates", mocks.coords)
        monkeypatch.setattr(config, "check_hydrodynamic_data_variables", mocks.variables)
        monkeypatch.setattr(config, "check_hydrodynamic_data_temporal_coverage", mocks.temporal)
        monkeypatch.setattr(config, "precompute_station_mapping", mocks.precompute)
        monkeypatch.setattr(config, "transpose_data_in_accepted_order", mocks.transpose)
        return mocks

    @pytest.fixture
    def env(self):
        return SimpleNamespace(graph=object())

    def test_requires_graph(self, patched):
        with pytest.raises(NotImplementedError, match="graph"):
            HydrodynamicData(make_dataset(), env=SimpleNamespace())

    def test_validations_called(self, patched, env, ds):
        HydrodynamicData(ds, env=env)
        patched.coords.assert_called_once_with(ds)
        patched.variables.assert_called_once_with(ds)
        patched.temporal.assert_called_once_with(env, ds)
        patched.transpose.assert_called_once_with(ds)

    def test_validation_error_propagates_and_leaves_manager_empty(self, patched, env, ds):
        patched.variables.side_effect = ValueError("bad variables")
        with pytest.raises(ValueError, match="bad variables"):
            HydrodynamicData(ds, env=env)
        assert HydrodynamicDataManager().hydrodynamic_data is None

    def test_sets_env_flag_and_manager_data(self, patched, env, ds):
        HydrodynamicData(ds, env=env)
        assert env.hydrodynamics is True
        assert HydrodynamicDataManager().hydrodynamic_data is ds

    def test_time_array(self, patched, env, ds):
        HydrodynamicData(ds, env=env)
        np.testing.assert_array_equal(
            HydrodynamicDataManager().time_array, TIMES.astype(np.int64))

    def test_station_data_cache(self, patched, env, ds):
        HydrodynamicData(ds, env=env)
        cache = HydrodynamicDataManager().station_data_cache
        assert set(cache) == {"A", "B"}
        np.testing.assert_array_equal(cache["B"]["Water level"], 10 + np.arange(6.0))
        np.testing.assert_array_equal(cache["A"]["Nautical depth"], np.full(6, 10.0))

    def test_missing_variables_cached_as_none(self, patched, env, ds):
        HydrodynamicData(ds, env=env)
        cache = HydrodynamicDataManager().station_data_cache
        assert cache["A"]["Salinity"] is None and cache["A"]["Temperature"] is None

    def test_cached_parameters(self, patched, env, ds):
        HydrodynamicData(ds, env=env)
        assert HydrodynamicDataManager().cached_parameters == [
            "Water level", "Current velocity", "Current direction",
            "Nautical depth", "Salinity", "Temperature"]

    def test_station_mapping_precomputed(self, patched, env, ds):
        HydrodynamicData(ds, env=env)
        patched.precompute.assert_called_once_with(HydrodynamicDataManager(), env.graph)

    def test_manager_usable_after_init(self, patched, env, ds):
        HydrodynamicData(ds, env=env)
        np.testing.assert_array_equal(
            HydrodynamicDataManager().get_water_level("A"), np.arange(6.0))