"""utils: creating and editing hydrodynamic datasets."""
from datetime import datetime
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import opentnsim.environment.utils as utils
from helpers import TIMES, make_dataset


def make_env(nodes=("A", "B"), hours=1):
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    return SimpleNamespace(
        graph=graph,
        simulation_start=datetime(2020, 1, 1, 0, 0),
        simulation_stop=datetime(2020, 1, 1, hours, 0),
    )


def ns(*times):
    return np.array(times, dtype="datetime64[ns]")


class TestCreateDefaultDataset:
    def test_default_properties_and_values(self):
        out = utils.create_default_hydrodynamic_dataset(make_env())
        assert set(out.data_vars) == {"Water level", "Nautical depth"}
        assert out["Water level"].dims == ("STATION", "TIME")
        assert (out["Water level"] == 999.0).all()
        assert (out["Nautical depth"] == -999.0).all()
        assert list(out["STATION"].values) == ["A", "B"]

    def test_default_frequency_is_five_minutes(self):
        out = utils.create_default_hydrodynamic_dataset(make_env(hours=1))
        assert out.sizes["TIME"] == 13

    def test_custom_frequency_and_properties(self):
        out = utils.create_default_hydrodynamic_dataset(
            make_env(), properties=("Water level",), freq=pd.Timedelta(minutes=30))
        assert out.sizes["TIME"] == 3
        assert list(out.data_vars) == ["Water level"]

    def test_property_without_default_raises(self):
        with pytest.raises(KeyError):
            utils.create_default_hydrodynamic_dataset(make_env(), properties=("Salinity",))


class TestAddSpecificDataOnNode:
    @pytest.fixture
    def base(self):
        return utils.create_default_hydrodynamic_dataset(make_env(), freq=pd.Timedelta(minutes=30))

    def test_sets_values_on_one_node_only(self, base):
        times = list(base["TIME"].values)
        out = utils.add_specific_environmental_data_on_node(
            base, "A", "Water level", times, np.array([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(out["Water level"].sel(STATION="A"), [1, 2, 3])
        assert (out["Water level"].sel(STATION="B") == 999.0).all()

    def test_returns_same_dataset(self, base):
        out = utils.add_specific_environmental_data_on_node(
            base, "A", "Water level", list(base["TIME"].values), np.array([1.0, 2.0, 3.0]))
        assert out is base

    def test_string_times(self, base):
        times = ["2020-01-01T00:00", "2020-01-01T00:30", "2020-01-01T01:00"]
        out = utils.add_specific_environmental_data_on_node(
            base, "A", "Water level", times, np.array([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(out["Water level"].sel(STATION="A"), [1, 2, 3])

    def test_interpolates_to_dataset_times(self, base):
        times = np.array(["2019-12-31T23:00", "2020-01-01T00:00",
                          "2020-01-01T01:00", "2020-01-01T02:00"], dtype="datetime64[h]")
        out = utils.add_specific_environmental_data_on_node(
            base, "A", "Water level", times, np.array([0.0, 10.0, 20.0, 30.0]))
        np.testing.assert_allclose(out["Water level"].sel(STATION="A"), [10, 15, 20])

    def test_times_not_covering_dataset_raise(self, base):
        times = ns("2020-01-01T00:30", "2020-01-01T01:00")
        with pytest.raises(ValueError, match="do not cover"):
            utils.add_specific_environmental_data_on_node(
                base, "A", "Water level", times, np.array([1.0, 2.0]))


class TestAddSpecificData:
    @pytest.fixture
    def base(self):
        # 00:00, 00:30, 01:00, 01:30, 02:00
        return utils.create_default_hydrodynamic_dataset(
            make_env(hours=2), freq=pd.Timedelta(minutes=30))

    @staticmethod
    def new(times, values, var="Water level", station="A"):
        return xr.Dataset(
            {var: (("STATION", "TIME"), np.array([values], dtype=float))},
            coords={"STATION": [station], "TIME": times},
        )

    def test_interpolates_new_data_onto_dataset_times(self, base):
        new = self.new(ns("2020-01-01T00:00", "2020-01-01T01:00", "2020-01-01T02:00"), [0, 10, 20])
        out = utils.add_specific_environmental_data(base, new)
        np.testing.assert_allclose(out["Water level"].sel(STATION="A"), [0, 5, 10, 15, 20])
        assert (out["Water level"].sel(STATION="B") == 999.0).all()

    def test_returns_same_dataset(self, base):
        new = self.new(ns("2020-01-01T00:00", "2020-01-01T02:00"), [0, 20])
        assert utils.add_specific_environmental_data(base, new) is base

    def test_partial_overlap_keeps_original_values(self, base):
        new = self.new(ns("2020-01-01T00:00", "2020-01-01T01:00"), [0, 10])
        out = utils.add_specific_environmental_data(base, new)
        np.testing.assert_allclose(out["Water level"].sel(STATION="A"), [0, 5, 10, 999, 999])

    def test_no_overlap_warns_and_keeps_values(self, base):
        new = self.new(ns("2021-01-01T00:00", "2021-01-01T01:00"), [0, 10])
        with pytest.warns(UserWarning, match="No matching TIME overlap"):
            out = utils.add_specific_environmental_data(base, new)
        assert (out["Water level"] == 999.0).all()

    def test_variable_not_in_dataset_is_skipped(self, base):
        new = self.new(ns("2020-01-01T00:00", "2020-01-01T02:00"), [1, 2], var="Salinity")
        out = utils.add_specific_environmental_data(base, new)
        assert "Salinity" not in out.data_vars
        assert (out["Water level"] == 999.0).all()


class TestInterpolateDataOnRoute:
    @pytest.fixture
    def ds(self):
        return xr.Dataset(
            {
                "Water level": (("STATION", "TIME"), np.array([[0.0] * 3, [-1.0] * 3, [100.0] * 3])),
                "Nautical depth": (("STATION", "TIME"), np.array([[10.0] * 3, [-1.0] * 3, [30.0] * 3])),
            },
            coords={"STATION": ["A", "B", "C"], "TIME": TIMES[:3]},
        )

    @pytest.fixture(autouse=True)
    def edge_lengths(self, monkeypatch):
        lengths = {("A", "B"): 100.0, ("B", "C"): 300.0}
        monkeypatch.setattr(utils, "get_length_of_edge", lambda graph, edge: lengths[edge])

    def test_interior_node_is_interpolated_by_distance(self, ds):
        out = utils.interpolate_data_on_route(ds, ["A", "B", "C"], graph=None)
        # B is at 100 / 400 = 25 % of the route
        assert (out["Water level"].sel(STATION="B") == 25.0).all()
        assert (out["Nautical depth"].sel(STATION="B") == 15.0).all()

    def test_end_nodes_are_unchanged(self, ds):
        out = utils.interpolate_data_on_route(ds, ["A", "B", "C"], graph=None)
        assert (out["Water level"].sel(STATION="A") == 0.0).all()
        assert (out["Water level"].sel(STATION="C") == 100.0).all()

    def test_only_selected_variables(self, ds):
        out = utils.interpolate_data_on_route(ds, ["A", "B", "C"], graph=None, variables=["Water level"])
        assert (out["Water level"].sel(STATION="B") == 25.0).all()
        assert (out["Nautical depth"].sel(STATION="B") == -1.0).all()

    def test_returns_same_dataset(self, ds):
        assert utils.interpolate_data_on_route(ds, ["A", "B", "C"], graph=None) is ds


class TestOverwriteDataFromAnotherNode:
    def test_copies_all_variables(self, ds):
        out = utils.overwrite_data_on_node_with_data_from_another_node(ds, "A", "B")
        np.testing.assert_array_equal(out["Water level"].sel(STATION="B"), np.arange(6.0))
        np.testing.assert_array_equal(out["Nautical depth"].sel(STATION="B"), np.full(6, 10.0))
        assert out is ds

    def test_copies_only_selected_variables(self, ds):
        out = utils.overwrite_data_on_node_with_data_from_another_node(ds, "A", "B", variables=["Water level"])
        np.testing.assert_array_equal(out["Water level"].sel(STATION="B"), np.arange(6.0))
        np.testing.assert_array_equal(out["Nautical depth"].sel(STATION="B"), np.full(6, 20.0))

    def test_unknown_source_station(self, ds):
        with pytest.raises(ValueError, match="Source station"):
            utils.overwrite_data_on_node_with_data_from_another_node(ds, "Z", "B")

    def test_unknown_target_station(self, ds):
        with pytest.raises(ValueError, match="Target station"):
            utils.overwrite_data_on_node_with_data_from_another_node(ds, "A", "Z")

    def test_unknown_variable(self, ds):
        with pytest.raises(ValueError, match="Variable"):
            utils.overwrite_data_on_node_with_data_from_another_node(ds, "A", "B", variables=["Foo"])


class TestSetStationValue:
    def test_sets_all_values_of_one_station(self, ds):
        out = utils.set_station_value(ds, "B", "Water level", 3.5)
        assert (out["Water level"].sel(STATION="B") == 3.5).all()
        np.testing.assert_array_equal(out["Water level"].sel(STATION="A"), np.arange(6.0))
        assert out is ds

    def test_unknown_variable(self, ds):
        with pytest.raises(ValueError, match="Variable"):
            utils.set_station_value(ds, "A", "Foo", 1)

    def test_unknown_station(self, ds):
        with pytest.raises(ValueError, match="Station"):
            utils.set_station_value(ds, "Z", "Water level", 1)
