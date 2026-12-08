"""Singleton behaviour of HydrodynamicDataManager."""
from opentnsim.environment.mixins.hydrodynamics import HydrodynamicDataManager


class TestSingleton:
    def test_same_instance(self):
        assert HydrodynamicDataManager() is HydrodynamicDataManager()

    def test_state_is_shared(self):
        HydrodynamicDataManager().hydrodynamic_data = "x"
        assert HydrodynamicDataManager().hydrodynamic_data == "x"

    def test_initial_state(self, empty_manager):
        assert empty_manager.hydrodynamic_data is None
        assert empty_manager.hydrodynamic_times is None
        assert empty_manager.hydrodynamic_times_ns is None
        assert empty_manager.station_cache == {}
        assert empty_manager.station_data_cache == {}

    def test_caches_recreated_on_old_instance(self, empty_manager):
        del empty_manager.station_cache
        del empty_manager.station_data_cache
        m = HydrodynamicDataManager()
        assert m.station_cache == {}
        assert m.station_data_cache == {}
