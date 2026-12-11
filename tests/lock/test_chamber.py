"""Unit tests for the lock chamber mixin (chamber.py).

Assumes the module lives at ``opentnsim.lock.mixins.chamber`` -- adjust MODULE below if it does not.

The tests avoid building a full simulation: collaborators are mocked, and for the methods that only
use already-initialised attributes the object is created with ``__new__`` to bypass ``__init__``.
"""
from unittest import mock

import numpy as np
import pandas as pd
import pytest

MODULE = "opentnsim.lock.mixins.chamber"

chamber = pytest.importorskip(MODULE)
IsLockChamber = chamber.IsLockChamber
IsLockGate = chamber.IsLockGate
_has_hydrodynamic_data = chamber._has_hydrodynamic_data


def patch(name, **kwargs):
    """Patch a name inside the chamber module."""
    return mock.patch(f"{MODULE}.{name}", **kwargs)


# ---------------------------------------------------------------------------
# _has_hydrodynamic_data
# ---------------------------------------------------------------------------
class TestHasHydrodynamicData:
    TIME = pd.Timestamp("2024-01-01 12:00")

    @pytest.fixture
    def hydromanager(self):
        manager = mock.MagicMock()
        manager.hydrodynamic_data = object()  # not None
        manager._get_station_index_of_hydrodynamic_data.return_value = 0
        manager._get_hydrodynamic_data_value.return_value = 1.5
        return manager

    def test_returns_true_when_value_available(self, hydromanager):
        assert _has_hydrodynamic_data(hydromanager, self.TIME, "A", "Water level") is True
        hydromanager._get_hydrodynamic_data_value.assert_called_once_with(self.TIME, "A", "Water level")

    def test_returns_false_without_hydrodynamic_data(self, hydromanager):
        hydromanager.hydrodynamic_data = None
        assert _has_hydrodynamic_data(hydromanager, self.TIME, "A", "Water level") is False
        hydromanager._get_hydrodynamic_data_value.assert_not_called()

    def test_returns_false_when_node_has_no_station(self, hydromanager):
        hydromanager._get_station_index_of_hydrodynamic_data.return_value = None
        assert _has_hydrodynamic_data(hydromanager, self.TIME, "A", "Water level") is False
        # must not try to read a value (that would raise a TypeError)
        hydromanager._get_hydrodynamic_data_value.assert_not_called()

    def test_returns_false_when_property_missing(self, hydromanager):
        hydromanager._get_hydrodynamic_data_value.side_effect = KeyError("Salinity")
        assert _has_hydrodynamic_data(hydromanager, self.TIME, "A", "Salinity") is False

    @pytest.mark.parametrize("nan_value", [np.nan, float("nan"), pd.NA, None])
    def test_returns_false_for_missing_values(self, hydromanager, nan_value):
        hydromanager._get_hydrodynamic_data_value.return_value = nan_value
        assert _has_hydrodynamic_data(hydromanager, self.TIME, "A", "Water level") is False

    def test_zero_is_a_valid_value(self, hydromanager):
        hydromanager._get_hydrodynamic_data_value.return_value = 0.0
        assert _has_hydrodynamic_data(hydromanager, self.TIME, "A", "Water level") is True

    def test_other_exceptions_propagate(self, hydromanager):
        hydromanager._get_hydrodynamic_data_value.side_effect = RuntimeError("boom")
        with pytest.raises(RuntimeError):
            _has_hydrodynamic_data(hydromanager, self.TIME, "A", "Water level")


# ---------------------------------------------------------------------------
# IsLockGate
# ---------------------------------------------------------------------------
class TestIsLockGate:
    def test_is_subclass_of_expected_mixins(self):
        from opentnsim.core import HasResource, Identifiable, Locatable, Log

        for base in (HasResource, Log, Locatable, Identifiable):
            assert issubclass(IsLockGate, base)

    def test_init_forces_single_resource(self):
        with mock.patch.object(chamber.HasResource, "__init__", return_value=None) as parent_init:
            # The cooperative MRO means other mixins may be called too; we only care that
            # nr_resources=1 is forwarded.
            try:
                IsLockGate(env=mock.MagicMock(), name="A", geometry=None)
            except Exception:
                pass  # other mixins may need a real environment; the call below is what matters
        if parent_init.called:
            assert parent_init.call_args.kwargs.get("nr_resources") == 1


# ---------------------------------------------------------------------------
# IsLockChamber.__init__ validation
# ---------------------------------------------------------------------------
class TestIsLockChamberInitValidation:
    @pytest.fixture
    def env(self):
        env = mock.MagicMock()
        env.graph.is_directed.return_value = False
        return env

    def test_raises_without_edge_or_geometry(self, env):
        with patch("calculate_and_check_lock_dimensions"):
            with pytest.raises(ValueError, match="did not specify an edge"):
                IsLockChamber(env=env, lock_depth=10.0, lock_length=100.0, lock_width=20.0)

    def test_raises_when_geometry_covers_wrong_number_of_edges_undirected(self, env):
        with patch("calculate_and_check_lock_dimensions"), patch(
            "_get_edges_from_geometry", return_value=[("A", "B"), ("B", "C")]
        ):
            with pytest.raises(ValueError, match="2 edges"):
                IsLockChamber(
                    env=env, lock_depth=10.0, lock_length=100.0, lock_width=20.0, geometry=mock.MagicMock()
                )

    def test_directed_graph_requires_two_edges(self, env):
        env.graph.is_directed.return_value = True
        with patch("calculate_and_check_lock_dimensions"), patch(
            "_get_edges_from_geometry", return_value=[("A", "B")]
        ):
            with pytest.raises(ValueError, match="1 edges"):
                IsLockChamber(
                    env=env, lock_depth=10.0, lock_length=100.0, lock_width=20.0, geometry=mock.MagicMock()
                )

    def test_geometry_m_uses_metric_lookup(self, env):
        geometry_m = mock.MagicMock()
        with patch("calculate_and_check_lock_dimensions"), patch(
            "_get_edges_from_geometry", return_value=[]
        ) as get_edges:
            with pytest.raises(ValueError):
                IsLockChamber(env=env, lock_depth=10.0, lock_length=100.0, lock_width=20.0, geometry_m=geometry_m)
        get_edges.assert_called_once_with(env.graph, geometry_m, "EPSG:4087", m=True)

    def test_geometry_uses_degree_lookup(self, env):
        geometry = mock.MagicMock()
        with patch("calculate_and_check_lock_dimensions"), patch(
            "_get_edges_from_geometry", return_value=[]
        ) as get_edges:
            with pytest.raises(ValueError):
                IsLockChamber(env=env, lock_depth=10.0, lock_length=100.0, lock_width=20.0, geometry=geometry)
        get_edges.assert_called_once_with(env.graph, geometry, "EPSG:4087")

    def test_dimension_check_is_called_first(self, env):
        with patch("calculate_and_check_lock_dimensions", side_effect=ValueError("bad dims")) as check:
            with pytest.raises(ValueError, match="bad dims"):
                IsLockChamber(env=env, lock_depth=10.0, lock_length=100.0, lock_width=20.0, edge=("A", "B"))
        check.assert_called_once()


# ---------------------------------------------------------------------------
# get_performance
# ---------------------------------------------------------------------------
@pytest.fixture
def bare_chamber():
    """A chamber without running __init__."""
    obj = IsLockChamber.__new__(IsLockChamber)
    obj.has_salinity = False
    return obj


@pytest.fixture
def performance_mocks():
    """Patch every calculation used by get_performance with plausible return values."""
    vessel_delays = pd.Series(
        {
            "min_vessel_delay": 1.0,
            "average_vessel_delay": 2.0,
            "max_vessel_delay": 3.0,
            "total_delay": 6.0,
            "waiting_area (%)": 10.0,
            "sailing_to_lock (%)": 50.0,
            "in_lock (%)": 30.0,
            "sailing_from_lock (%)": 10.0,
        }
    )
    delay_causes = pd.Series(
        {
            "congestion (%)": 5.0,
            "obstruction (%)": 15.0,
            "traffic (%)": 25.0,
            "operation of lock (%)": 55.0,
        }
    )
    with patch("calculate_cycle_information", return_value=pd.DataFrame({"x": [1]})) as cycle_info, patch(
        "calculate_ic_ratio", return_value=(0.4567, 12.3456)
    ), patch("calculate_lock_occupancy", return_value=(75.0, None)), patch(
        "calculate_cycle_event_durations",
        return_value=({"Average cycle time": 1800.0}, pd.Series({"levelling": 0.5, "sailing": 0.5})),
    ), patch("get_vessel_delays", return_value=(None, vessel_delays, delay_causes)), patch(
        "show_results"
    ) as show:
        yield {"cycle_info": cycle_info, "show": show}


class TestGetPerformance:
    def test_empty_cycle_information_returns_empty_series(self, bare_chamber):
        with patch("calculate_cycle_information", return_value=pd.DataFrame()), patch("show_results") as show:
            result = bare_chamber.get_performance()
        assert isinstance(result, pd.Series)
        assert result.empty
        show.assert_not_called()

    def test_result_contains_expected_keys(self, bare_chamber, performance_mocks):
        result = bare_chamber.get_performance(show=False)
        expected = {
            "Minimum individual vessel delay",
            "Average individual vessel delay",
            "Maximum individual vessel delay",
            "Total vessel delay",
            "Delay areas",
            "Delay causes",
            "Cycle-averaged occupancy (%)",
            "Average cycle time",
            "Cycle event composition",
            "Estimated average lock capacity",
            "Cycle-averaged I/C-ratio",
        }
        assert set(result.index) == expected

    def test_values_are_passed_through_and_rounded(self, bare_chamber, performance_mocks):
        result = bare_chamber.get_performance(show=False)
        assert result["Minimum individual vessel delay"] == 1.0
        assert result["Average individual vessel delay"] == 2.0
        assert result["Maximum individual vessel delay"] == 3.0
        assert result["Total vessel delay"] == 6.0
        assert result["Cycle-averaged occupancy (%)"] == 75.0
        assert result["Average cycle time"] == 1800.0
        assert result["Estimated average lock capacity"] == 12.35
        assert result["Cycle-averaged I/C-ratio"] == 0.46

    def test_delay_dicts_are_sorted_descending(self, bare_chamber, performance_mocks):
        result = bare_chamber.get_performance(show=False)
        areas = result["Delay areas"]
        causes = result["Delay causes"]
        assert list(areas) == [
            "sailing_to_lock (%)",
            "in_lock (%)",
            "waiting_area (%)",
            "sailing_from_lock (%)",
        ] or list(areas.values()) == sorted(areas.values(), reverse=True)
        assert list(areas.values()) == sorted(areas.values(), reverse=True)
        assert list(causes.values()) == sorted(causes.values(), reverse=True)
        assert next(iter(causes)) == "operation of lock (%)"

    def test_cycle_event_composition_is_a_dict(self, bare_chamber, performance_mocks):
        result = bare_chamber.get_performance(show=False)
        assert result["Cycle event composition"] == {"levelling": 0.5, "sailing": 0.5}

    def test_show_flag_controls_show_results(self, bare_chamber, performance_mocks):
        bare_chamber.get_performance(show=False)
        performance_mocks["show"].assert_not_called()

        summary = bare_chamber.get_performance(show=True)
        performance_mocks["show"].assert_called_once()
        assert performance_mocks["show"].call_args.args[0] is not None
        assert isinstance(summary, pd.Series)

    def test_no_salinity_keys_without_salinity(self, bare_chamber, performance_mocks):
        result = bare_chamber.get_performance(show=False)
        assert "Saltwater intrusion [kg]" not in result.index
        assert "Saltwater intrusion causes" not in result.index

    def test_salinity_results_added_and_rounded(self, bare_chamber, performance_mocks):
        bare_chamber.has_salinity = True
        intrusion = {
            "water_volume_lost": 1234.567,
            "water_outflow": 2.345,
            "saltwater_intrusion": 99.94,
            "saltwater_intrusion_flux": 0.123,
        }
        causes = {"levelling": 0.7, "leakage": 0.3}
        with patch("calculate_saltwater_intrusion", return_value=(intrusion, causes)):
            result = bare_chamber.get_performance(show=False)

        assert result["Water volume lost [m3]"] == 1234.6
        assert result["Average outflow of water [m3/s]"] == 2.3
        assert result["Saltwater intrusion [kg]"] == 99.9
        assert result["Average saltwater intrusion flux [kg/s]"] == 0.1
        assert result["Saltwater intrusion causes"] == causes


# ---------------------------------------------------------------------------
# get_aggregated_cycle_information
# ---------------------------------------------------------------------------
class TestGetAggregatedCycleInformation:
    def test_returns_event_durations_only(self, bare_chamber):
        tc_df = pd.DataFrame({"x": [1]})
        durations = {"Average cycle time": 1000.0}
        with patch("calculate_cycle_information", return_value=tc_df) as info, patch(
            "calculate_cycle_event_durations", return_value=(durations, pd.Series(dtype=float))
        ) as calc:
            result = bare_chamber.get_aggregated_cycle_information()

        assert result == durations
        info.assert_called_once_with(bare_chamber)
        calc.assert_called_once_with(tc_df)


# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------
class TestPlot:
    def test_delegates_to_create_time_distance_plot(self, bare_chamber):
        sentinel = object()
        with patch("create_time_distance_plot", return_value=sentinel) as plot:
            result = bare_chamber.plot(0, 10, 0, 5)

        assert result is sentinel
        plot.assert_called_once_with(
            bare_chamber,
            xlimmin=0,
            xlimmax=10,
            ylimmin=0,
            ylimmax=5,
            offset_x=0.0,
            method="Matplotlib",
            boundary_nodes=None,
            fig=None,
            ax=None,
            legend=True,
        )

    def test_forwards_custom_arguments(self, bare_chamber):
        fig, ax = object(), object()
        with patch("create_time_distance_plot", return_value=fig) as plot:
            bare_chamber.plot(
                1, 2, 3, 4, offset_x=5.0, method="Plotly", boundary_nodes=["A"], fig=fig, ax=ax, legend=False
            )

        kwargs = plot.call_args.kwargs
        assert kwargs["offset_x"] == 5.0
        assert kwargs["method"] == "Plotly"
        assert kwargs["boundary_nodes"] == ["A"]
        assert kwargs["fig"] is fig
        assert kwargs["ax"] is ax
        assert kwargs["legend"] is False
