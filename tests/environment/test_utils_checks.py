"""utils: validation helpers, transpose and sort."""
import warnings
from datetime import datetime
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
import xarray as xr

import opentnsim.environment.utils as utils
from helpers import TIMES, make_dataset


class TestCheckCoordinates:
    def test_valid(self, ds):
        utils.check_hydrodynamic_data_coordinates(ds)

    def test_layer_is_accepted(self, ds):
        utils.check_hydrodynamic_data_coordinates(ds.assign_coords(LAYER=[0, 1]))

    def test_unsupported_coordinate_raises(self, ds):
        ds = ds.assign_coords(FOO=("STATION", [1, 2]))
        with pytest.raises(ValueError, match="FOO"):
            utils.check_hydrodynamic_data_coordinates(ds)

    def test_missing_station_raises(self):
        ds = xr.Dataset({"x": ("TIME", np.arange(3.0))}, coords={"TIME": TIMES[:3]})
        with pytest.raises(ValueError, match="STATION"):
            utils.check_hydrodynamic_data_coordinates(ds)

    def test_missing_time_raises(self):
        ds = xr.Dataset({"x": ("STATION", np.arange(2.0))}, coords={"STATION": ["A", "B"]})
        with pytest.raises(ValueError, match="TIME"):
            utils.check_hydrodynamic_data_coordinates(ds)


class TestCheckVariables:
    def test_valid_gives_no_warning(self, ds):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            utils.check_hydrodynamic_data_variables(ds)

    def test_unsupported_variable_warns(self):
        ds = make_dataset({"Foo": (("STATION", "TIME"), np.zeros((2, 6)))})
        with pytest.warns(UserWarning, match="Foo"):
            utils.check_hydrodynamic_data_variables(ds)


class TestCheckTemporalCoverage:
    def env(self, start, stop):
        return SimpleNamespace(simulation_start=start, simulation_stop=stop)

    def test_covered(self, ds):
        utils.check_hydrodynamic_data_temporal_coverage(
            self.env(datetime(2020, 1, 1, 0), datetime(2020, 1, 1, 5)), ds)

    def test_starts_too_late_raises(self, ds):
        env = self.env(datetime(2019, 12, 31), datetime(2020, 1, 1, 5))
        with pytest.raises(ValueError, match="starting"):
            utils.check_hydrodynamic_data_temporal_coverage(env, ds)

    def test_ends_too_early_raises(self, ds):
        env = self.env(datetime(2020, 1, 1), datetime(2020, 1, 2))
        with pytest.raises(ValueError, match="until"):
            utils.check_hydrodynamic_data_temporal_coverage(env, ds)


class TestCheckSpatialCoverage:
    def test_all_nodes_present(self, ds):
        g = nx.Graph()
        g.add_nodes_from(["A", "B"])
        utils.check_hydrodynamic_data_spatial_coverage(g, ds)

    def test_missing_node_raises(self, ds):
        g = nx.Graph()
        g.add_nodes_from(["A", "Z"])
        with pytest.raises(ValueError, match="Z"):
            utils.check_hydrodynamic_data_spatial_coverage(g, ds)


class TestTranspose:
    def test_without_layer(self, ds):
        out = utils.transpose_data_in_accepted_order(ds.transpose("TIME", "STATION"))
        assert out["Water level"].dims == ("STATION", "TIME")

    def test_with_layer(self):
        ds = xr.Dataset(
            {"Current velocity": (("TIME", "LAYER", "STATION"), np.zeros((6, 3, 2)))},
            coords={"TIME": TIMES, "LAYER": [0, 1, 2], "STATION": ["A", "B"]},
        )
        out = utils.transpose_data_in_accepted_order(ds)
        assert out["Current velocity"].dims == ("STATION", "TIME", "LAYER")


class TestSortData:
    @staticmethod
    def graph(nodes):
        g = nx.Graph()
        g.add_nodes_from(nodes)
        return g

    def test_stations_follow_graph_order(self, ds):
        out = utils.sort_data(self.graph(["B", "A"]), ds)
        assert list(out["STATION"].values) == ["B", "A"]
        np.testing.assert_array_equal(out["Water level"].values[0], 10 + np.arange(6.0))

    def test_times_are_sorted(self, ds):
        reversed_ds = ds.isel(TIME=slice(None, None, -1))
        out = utils.sort_data(self.graph(["A", "B"]), reversed_ds)
        np.testing.assert_array_equal(out["TIME"].values, TIMES)
        np.testing.assert_array_equal(out["Water level"].sel(STATION="A").values, np.arange(6.0))

    def test_node_without_data_becomes_nan(self, ds):
        out = utils.sort_data(self.graph(["A", "B", "C"]), ds)
        assert np.isnan(out["Water level"].sel(STATION="C")).all()

    def test_layers_are_sorted(self):
        ds = xr.Dataset(
            {"v": (("STATION", "TIME", "LAYER"), np.arange(12.0).reshape(2, 2, 3))},
            coords={"STATION": ["A", "B"], "TIME": TIMES[:2], "LAYER": [2, 0, 1]},
        )
        out = utils.sort_data(self.graph(["A", "B"]), ds)
        assert list(out["LAYER"].values) == [0, 1, 2]
        assert out["v"].sel(STATION="A", TIME=TIMES[0], LAYER=0).item() == 1.0
