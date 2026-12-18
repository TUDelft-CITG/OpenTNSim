"""The event table folium plot must handle non-finite attribute values (inf, -inf, nan)."""

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString

from opentnsim.core.visualizations import plot_gdf_eventtable_folium


def test_plot_gdf_eventtable_folium_ignores_inf_in_color_scale():
    gdf = gpd.GeoDataFrame(
        {"value": [1.0, np.inf, -np.inf, np.nan, 2.0]},
        geometry=[
            LineString([(4.0, 52.0), (4.1, 52.1)]),
            LineString([(4.1, 52.1), (4.2, 52.2)]),
            LineString([(4.2, 52.2), (4.3, 52.3)]),
            LineString([(4.3, 52.3), (4.4, 52.4)]),
            LineString([(4.4, 52.4), (4.5, 52.5)]),
        ],
        crs="EPSG:4326",
    )

    folium_map = plot_gdf_eventtable_folium(gdf, attr="value", colormap="CO2")

    assert hasattr(folium_map, "get_root")


def test_plot_gdf_eventtable_folium_all_nonfinite():
    gdf = gpd.GeoDataFrame(
        {"value": [np.inf, -np.inf, np.nan]},
        geometry=[
            LineString([(4.0, 52.0), (4.1, 52.1)]),
            LineString([(4.1, 52.1), (4.2, 52.2)]),
            LineString([(4.2, 52.2), (4.3, 52.3)]),
        ],
        crs="EPSG:4326",
    )

    folium_map = plot_gdf_eventtable_folium(gdf, attr="value", colormap="CO2")

    assert hasattr(folium_map, "get_root")
