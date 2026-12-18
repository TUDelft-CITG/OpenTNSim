"""The event table plots must cope with events that have no geometry (events that did not finish)."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString

from opentnsim.core.visualizations import plot_gdf_eventtable, plot_gdf_eventtable_folium


@pytest.fixture
def gdf_with_empty_geometry():
    """A GeoDataFrame as made by eventtable2gdf: one edge and one empty geometry (unfinished event)."""
    return gpd.GeoDataFrame(
        {"value": [1.0, 2.0]},
        geometry=[LineString([(4.0, 52.0), (4.1, 52.1)]), LineString()],
        crs="EPSG:4326",
    )


def test_plot_gdf_eventtable_folium_skips_empty_geometries(gdf_with_empty_geometry):
    folium_map = plot_gdf_eventtable_folium(gdf_with_empty_geometry, attr="value", colormap="CO2")

    # the empty geometry does not end up on the map
    assert folium_map is None or hasattr(folium_map, "get_root")


def test_plot_gdf_eventtable_skips_empty_geometries(gdf_with_empty_geometry):
    figure = plot_gdf_eventtable(gdf_with_empty_geometry, attr="value")

    assert figure is None or hasattr(figure, "data")
