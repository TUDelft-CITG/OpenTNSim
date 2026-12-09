"""utils: coordinates, closest nodes and the station mapping."""
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
import xarray as xr

import opentnsim.environment.utils as utils


def xy_dataset(xs, ys, x="X", y="Y"):
    return xr.Dataset(
        {x: ("STATION", np.array(xs, dtype=float)), y: ("STATION", np.array(ys, dtype=float))},
        coords={"STATION": ["A", "B"]},
    )


class TestAddLonLat:
    def test_identity_for_epsg_4326(self):
        ds = utils.add_lonlat_to_xr_dataset(xy_dataset([4.0, 5.0], [52.0, 53.0]), epsg_in="EPSG:4326")
        assert list(ds["LON"].values) == pytest.approx([4.0, 5.0])
        assert list(ds["LAT"].values) == pytest.approx([52.0, 53.0])
        assert ds["LON"].dims == ("STATION",)

    def test_web_mercator(self):
        ds = utils.add_lonlat_to_xr_dataset(
            xy_dataset([0.0, 111319.49079327357], [0.0, 0.0]), epsg_in="EPSG:3857")
        assert list(ds["LON"].values) == pytest.approx([0.0, 1.0], abs=1e-6)
        assert list(ds["LAT"].values) == pytest.approx([0.0, 0.0], abs=1e-6)

    def test_custom_variable_names(self):
        ds = utils.add_lonlat_to_xr_dataset(
            xy_dataset([4.0, 5.0], [52.0, 53.0], x="E", y="N"), x="E", y="N", epsg_in="EPSG:4326")
        assert list(ds["LON"].values) == pytest.approx([4.0, 5.0])

    @pytest.mark.parametrize("codes", [[4326, 4326], ["4326", "4326"], ["EPSG:4326", "EPSG:4326"]])
    def test_epsg_coordinate_formats(self, codes):
        ds = xy_dataset([4.0, 5.0], [52.0, 53.0]).assign_coords(EPSG=("STATION", codes))
        out = utils.add_lonlat_to_xr_dataset(ds)
        assert list(out["LON"].values) == pytest.approx([4.0, 5.0])
        assert list(out["LAT"].values) == pytest.approx([52.0, 53.0])

    def test_missing_station_coordinate(self):
        with pytest.raises(ValueError, match="STATION"):
            utils.add_lonlat_to_xr_dataset(xr.Dataset(), epsg_in="EPSG:4326")

    def test_no_epsg_information(self):
        with pytest.raises(ValueError, match="EPSG"):
            utils.add_lonlat_to_xr_dataset(xy_dataset([4.0, 5.0], [52.0, 53.0]))


class TestAddClosestNode:
    @pytest.fixture
    def ds(self):
        return xr.Dataset(
            {"v": ("STATION", [1.0, 2.0])},
            coords={"STATION": ["s1", "s2"],
                    "LON": ("STATION", [4.0, 6.0]),
                    "LAT": ("STATION", [52.0, 53.0])},
        )

    def test_station_is_replaced_by_closest_node(self, ds, monkeypatch):
        points = []

        def fake_closest(graph, point):
            points.append((point.x, point.y))
            return "N1" if point.x < 5 else "N2"

        monkeypatch.setattr(utils, "get_closest_node_to_geometry", fake_closest)
        out = utils.add_closest_node_to_xr_dataset(ds, graph=None)
        assert points == [(4.0, 52.0), (6.0, 53.0)]
        assert list(out["STATION"].values) == ["N1", "N2"]
        assert list(out["NAME"].values) == ["s1", "s2"]
        assert list(out["v"].values) == [1.0, 2.0]

    def test_custom_lon_lat_names(self, monkeypatch):
        ds = xr.Dataset(
            {"v": ("STATION", [1.0])},
            coords={"STATION": ["s1"], "x": ("STATION", [4.0]), "y": ("STATION", [52.0])},
        )
        monkeypatch.setattr(utils, "get_closest_node_to_geometry", lambda g, p: "N1")
        out = utils.add_closest_node_to_xr_dataset(ds, graph=None, lon="x", lat="y")
        assert list(out["STATION"].values) == ["N1"]


class TestPrecomputeStationMapping:
    @staticmethod
    def manager(stations):
        values = np.empty(len(stations), dtype=object)
        for i, s in enumerate(stations):
            values[i] = s
        return SimpleNamespace(hydrodynamic_data={"STATION": SimpleNamespace(values=values)})

    @staticmethod
    def graph(nodes):
        g = nx.Graph()
        g.add_nodes_from(nodes)
        return g

    def test_string_stations_filtered_by_graph(self):
        m = self.manager(["A", "B", "C"])
        utils.precompute_station_mapping(m, self.graph(["A", "B"]))
        assert m.station_cache == {"A": "A", "B": "B"}

    def test_integer_stations(self):
        m = self.manager([1, 2, 3])
        utils.precompute_station_mapping(m, self.graph([1, 3]))
        assert m.station_cache == {1: 1, 3: 3}

    def test_tuple_station_maps_every_node(self):
        m = self.manager([("A", "B"), ("C", "D")])
        utils.precompute_station_mapping(m, self.graph(["A", "B", "C", "D"]))
        assert m.station_cache == {"A": ("A", "B"), "B": ("A", "B"),
                                   "C": ("C", "D"), "D": ("C", "D")}

    def test_first_station_wins_for_shared_nodes(self):
        m = self.manager([("A", "B"), ("B", "C")])
        utils.precompute_station_mapping(m, self.graph(["A", "B", "C"]))
        assert m.station_cache["B"] == ("A", "B")
        assert m.station_cache["C"] == ("B", "C")

    def test_other_station_types_are_ignored(self):
        m = self.manager([1.5, "A"])
        utils.precompute_station_mapping(m, self.graph([1.5, "A"]))
        assert m.station_cache == {"A": "A"}
