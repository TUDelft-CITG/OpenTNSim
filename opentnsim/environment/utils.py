import datetime

import pandas as pd
import numpy as np
import xarray as xr
from pyproj import Transformer
from shapely.geometry import Point
import warnings

from opentnsim.environment.mixins.hydrodynamics import HydrodynamicDataManager
from opentnsim.graph.utils import get_length_of_edge, get_closest_node_to_geometry


# Variables that the simulation can use (and that the manager caches per station)
ACCEPTED_HYDRODYNAMIC_VARIABLES = [
    'Water level',
    'Current velocity',
    'Current direction',
    'Nautical depth',
    'Salinity',
    'Temperature',
]


# --------------------------------------------------------------------------- #
# Small shared helpers
# --------------------------------------------------------------------------- #
def _require_station(ds, station, label="Station"):
    """Raise a ValueError if the station is not in the dataset."""
    if station not in ds.STATION.values:
        raise ValueError(f"{label} '{station}' not found in dataset.")


def _require_variable(ds, variable):
    """Raise a ValueError if the variable is not in the dataset."""
    if variable not in ds.data_vars:
        raise ValueError(f"Variable '{variable}' not found in dataset.")


def get_nearest_time_index(times, target):
    """
    Index of the timestamp in a sorted array that is closest to a target.

    Works on datetime64 arrays (the target is converted with np.datetime64) and on
    numeric arrays such as integer nanoseconds (the target is used as is).
    Targets outside the range give the first or last index; on an exact tie the
    earlier timestamp is chosen.
    """
    times = np.asarray(times)
    if np.issubdtype(times.dtype, np.datetime64):
        target = np.datetime64(target)
    idx = np.searchsorted(times, target)

    if idx == 0:
        return 0
    if idx == len(times):
        return len(times) - 1

    before = idx - 1

    if abs(times[idx] - target) < abs(times[before] - target):
        return idx
    return before


def interpolate_in_time(original_times, series, target_times, allow_extrapolation=False):
    """
    Linearly interpolate a time series onto one or more timestamps.

    Parameters
    ----------
    original_times : array-like of datetime64
        Timestamps of the series (sorted).
    series : array-like
        Values at original_times.
    target_times : datetime64, str, or array-like of those
        Timestamp(s) to interpolate to. A single timestamp gives a single value.
    allow_extrapolation : bool, optional
        If False (default), a ValueError is raised for targets outside the range of
        original_times. If True, the first/last value is used outside the range.
    """
    original_num = np.asarray(original_times).astype("datetime64[ns]").astype(np.int64)
    target_num = np.asarray(target_times).astype("datetime64[ns]").astype(np.int64)

    if not allow_extrapolation:
        if target_num.min() < original_num.min() or target_num.max() > original_num.max():
            raise ValueError("Extrapolating outside original time range.")

    return np.interp(target_num, original_num, series)


def simulation_time_to_datetime64(simulation_time):
    """Convert a simulation time (seconds since the Unix epoch) to np.datetime64[ns].

    Note: the conversion goes through the local time zone of the machine (datetime.fromtimestamp).
    """
    return np.datetime64(datetime.datetime.fromtimestamp(simulation_time), "ns")


def build_station_data_cache(hydrodynamic_data, variables=None):
    """
    Cache the data per station: {station: {variable: values}}.

    Variables that are not in the dataset are cached as None.
    """
    if variables is None:
        variables = ACCEPTED_HYDRODYNAMIC_VARIABLES

    stations = hydrodynamic_data["STATION"].values
    available_vars = {
        var: hydrodynamic_data[var].values if var in hydrodynamic_data.data_vars else None
        for var in variables
    }
    return {
        station: {
            var: values[i] if values is not None else None
            for var, values in available_vars.items()
        }
        for i, station in enumerate(stations)
    }


# --------------------------------------------------------------------------- #
# Checks and preparation of the hydrodynamic data
# --------------------------------------------------------------------------- #
def check_hydrodynamic_data_coordinates(hydrodynamic_data):
    accepted_coordinates = ['STATION','TIME','LAYER']
    for coordinate in list(hydrodynamic_data.coords):
        if coordinate not in accepted_coordinates:
            raise ValueError(f"Data coordinate {coordinate} is not supported, only {accepted_coordinates} are supported")
    if 'STATION' not in list(hydrodynamic_data.coords):
        raise ValueError(f"Missing ''STATION'' coordinate in data.")
    if 'TIME' not in list(hydrodynamic_data.coords):
        raise ValueError(f"Missing ''TIME'' coordinate in data.")


def check_hydrodynamic_data_variables(hydrodynamic_data):
    accepted_data_variables = ACCEPTED_HYDRODYNAMIC_VARIABLES
    for data_variable in list(hydrodynamic_data.data_vars):
        if data_variable not in accepted_data_variables:
            warnings.warn(f"Data column {data_variable} is not used in the simulation, only {accepted_data_variables} are supported")


def check_hydrodynamic_data_temporal_coverage(env, hydrodynamic_data):
    time = hydrodynamic_data.TIME.values
    time_min, time_max = time.min(),time.max()
    if time_min > np.datetime64(env.simulation_start):
        raise ValueError(f"There is no available data starting at the simulation start time ''{env.simulation_start}''.")
    elif time_max < np.datetime64(env.simulation_stop):
        raise ValueError(f"There is no available data until the simulation stop time ''{env.simulation_stop}''.")


def check_hydrodynamic_data_spatial_coverage(graph, hydrodynamic_data):
    stations = hydrodynamic_data.STATION.values
    for node in graph.nodes:
        if node not in stations:
            raise ValueError(f"There is no data for node ''{node}''.")


def transpose_data_in_accepted_order(hydrodynamic_data):
    if 'LAYER' not in list(hydrodynamic_data.coords):
        hydrodynamic_data = hydrodynamic_data.transpose('STATION','TIME')
    else:
        hydrodynamic_data = hydrodynamic_data.transpose('STATION', 'TIME', 'LAYER')
    return hydrodynamic_data


def sort_data(graph, hydrodynamic_data):
    nodes = graph.nodes
    times = sorted(hydrodynamic_data.TIME.values)
    hydrodynamic_data = hydrodynamic_data.reindex(STATION=nodes)
    hydrodynamic_data = hydrodynamic_data.reindex(TIME=times)
    if 'LAYER' in list(hydrodynamic_data.coords):
        layers = sorted(hydrodynamic_data.LAYER.values)
        hydrodynamic_data = hydrodynamic_data.reindex(LAYER=layers)
    return hydrodynamic_data


# --------------------------------------------------------------------------- #
# Reading from the hydrodynamic data manager
# --------------------------------------------------------------------------- #
def find_station(node):
    hydromanager = HydrodynamicDataManager()
    return hydromanager.station_cache.get(node)


def get_water_depth(vessel, node, delay=0):

    manager = HydrodynamicDataManager()

    return manager.get_water_depth_at_simulation_time(
        node,
        vessel.env.now + delay,
    )


def get_depth_averaged_current_velocity(interpolation_depth, times, relative_layer_height, current_velocity, station_index):
    layer_boundaries = []
    average_current_velocity = []
    number_of_layers = len(relative_layer_height)

    hydromanager = HydrodynamicDataManager()
    water_level = hydromanager.hydrodynamic_data["Water level"][:, station_index].data
    MBL = hydromanager.hydrodynamic_data["Nautical depth"][:, station_index].data
    water_depth = water_level - MBL
    relative_water_depth = np.outer(water_depth, relative_layer_height)
    cumulative_water_depth = np.cumsum(relative_water_depth, axis=1)

    for ti in range(len(times)):
        layer_boundaries.append(np.interp(interpolation_depth, cumulative_water_depth[ti], np.arange(0, number_of_layers, 1)))
    layer_boundary = np.floor(layer_boundaries)
    relative_boundary_layer_thickness = layer_boundaries - layer_boundary

    for ti in range(len(times)):
        if int(layer_boundary[ti]) + 2 < len(relative_layer_height):
            rel_layer_heights = relative_layer_height[0 : int(layer_boundary[ti]) + 2].copy()
            rel_layer_heights[-1] = rel_layer_heights[-1] * relative_boundary_layer_thickness[ti]
            average_current_velocity.append(
                np.average(current_velocity[ti][0 : int(layer_boundary[ti]) + 2], weights=rel_layer_heights)
            )
        elif int(layer_boundary[ti]) == 0:
            average_current_velocity = current_velocity[ti]
        else:
            average_current_velocity.append(np.average(current_velocity[ti], weights=relative_layer_height))

    return average_current_velocity


def get_governing_current_velocity(vessel, node, time_start_index, time_end_index):
    hydromanager = HydrodynamicDataManager()
    hydrodynamic_data = hydromanager.hydrodynamic_data
    node_index = hydromanager._get_station_index_of_hydrodynamic_data(node)
    if node_index is None:
        raise KeyError(f"Station '{node}' not found in hydrodynamic data.")
    times = hydrodynamic_data['TIME'].values[time_start_index:time_end_index]
    relative_layer_height = hydrodynamic_data["LAYER"][:].data
    current_velocity = hydrodynamic_data["Current velocity"][time_start_index:time_end_index, node_index].data

    if "LAYER" in list(hydromanager.hydrodynamic_data["Current velocity"].dimensions):
        if vessel._T <= 5:
            current_velocity = get_depth_averaged_current_velocity(5, times, relative_layer_height, current_velocity, node_index)
        elif vessel._T <= 15:
            current_velocity = get_depth_averaged_current_velocity(
                vessel._T, times, relative_layer_height, current_velocity, node_index
            )
        else:
            current_velocity = [np.average(current_velocity[t], weights=relative_layer_height) for t in range(len(times))]

    if len(current_velocity) > 2:
        current_governing_current_velocity = current_velocity[2]
    else:
        current_governing_current_velocity = current_velocity[-1]

    return current_velocity, current_governing_current_velocity


# --------------------------------------------------------------------------- #
# Creating and editing hydrodynamic datasets
# --------------------------------------------------------------------------- #
def create_default_hydrodynamic_dataset(env, properties = ('Water level', 'Nautical depth'), freq = pd.Timedelta(minutes=5)):
    default_values = {'Water level': 999., 'Nautical depth': -999.}
    stations = list(env.graph.nodes)
    times = pd.date_range(env.simulation_start,env.simulation_stop, freq=freq)
    hydrodynamic_data = xr.Dataset()
    for property_ in properties:
        default_value = default_values[property_]
        property_data = np.ones([len(stations),len(times)])*default_value
        property_da = xr.DataArray(property_data,coords={'STATION':stations, 'TIME':times})
        hydrodynamic_data[property_] = property_da
    return hydrodynamic_data


def add_specific_environmental_data(hydrodynamic_dataset, new_dataset):
    for environmental_property in list(new_dataset.data_vars):
        if environmental_property not in hydrodynamic_dataset.data_vars:
            continue

        data_interp = new_dataset[environmental_property].interp(TIME=hydrodynamic_dataset.TIME)

        # check if interpolation produced valid values
        if data_interp.isnull().all():
            warnings.warn(f"No matching TIME overlap for '{environmental_property}'. "
                          "Original hydrodynamic values retained.")
            continue

        hydro_var = hydrodynamic_dataset[environmental_property]

        hydrodynamic_dataset[environmental_property].loc[
            dict(STATION=data_interp.STATION, TIME=data_interp.TIME)
        ] = np.where(
            np.isnan(data_interp.values),
            hydro_var.loc[dict(STATION=data_interp.STATION, TIME=data_interp.TIME)].values,
            data_interp.values
        )

    return hydrodynamic_dataset


def add_specific_environmental_data_on_node(hydrodynamic_dataset, node, environmental_property, times, values):
    """Add a time series for one property on one node; the times must cover the whole dataset.

    Implemented on top of add_specific_environmental_data: the series is wrapped in a one-station
    dataset and interpolated onto the TIME of the hydrodynamic dataset.
    """
    _require_station(hydrodynamic_dataset, node)
    _require_variable(hydrodynamic_dataset, environmental_property)

    hydro_times = hydrodynamic_dataset.TIME.values
    times = np.asarray(times, dtype="datetime64[ns]")
    if not (times.min() <= hydro_times.min() and times.max() >= hydro_times.max()):
        raise ValueError("Times do not cover the spectrum of the dataset")

    new_dataset = xr.Dataset(
        {environmental_property: (("STATION", "TIME"), np.asarray(values, dtype=float)[np.newaxis, :])},
        coords={"STATION": [node], "TIME": times},
    )
    return add_specific_environmental_data(hydrodynamic_dataset, new_dataset)


def interpolate_data_on_route(hydrodynamic_data, route, graph, variables=None):
    if variables is None:
        variables = list(hydrodynamic_data.data_vars)

    node_start = route[0]
    node_end = route[-1]
    total_distance_along_route = 0
    distances_along_route = [total_distance_along_route]
    for edge in zip(route[:-1], route[1:]):
        total_distance_along_route += get_length_of_edge(graph, edge)
        distances_along_route.append(total_distance_along_route)

    distances = np.array(distances_along_route)
    fraction_distances = distances / distances[-1]
    fraction_distances_da = xr.DataArray(fraction_distances, dims="route")

    for environmental_property in variables:
        data_start = hydrodynamic_data[environmental_property].sel({'STATION': node_start})
        data_end = hydrodynamic_data[environmental_property].sel({'STATION': node_end})
        interpolated_data = data_start + (data_end - data_start) * fraction_distances_da
        for i, node in enumerate(route):
            hydrodynamic_data[environmental_property].loc[dict(STATION=node)] = interpolated_data.isel(route=i)

    return hydrodynamic_data


def overwrite_data_on_node_with_data_from_another_node(ds, source_station, target_station, variables=None):
    """
    Copy data from one station to another in an xarray Dataset.

    Parameters:
    -----------
    ds : xr.Dataset
        The dataset containing station data.
    source_station : str
        Name of the station to copy data from.
    target_station : str
        Name of the station to overwrite.
    variables : list of str, optional
        List of variables to copy. If None, all variables are copied.

    Returns:
    --------
    xr.Dataset
        Dataset with updated target station data.
    """
    if variables is None:
        variables = list(ds.data_vars)

    _require_station(ds, source_station, "Source station")
    _require_station(ds, target_station, "Target station")

    for var in variables:
        _require_variable(ds, var)
        ds[var].loc[dict(STATION=target_station)] = ds[var].sel(STATION=source_station)

    return ds


def set_station_value(ds, station, variable, value):
    """
    Replace all data of a variable at a specific station with a single value.

    Parameters:
    -----------
    ds : xr.Dataset
        The xarray Dataset.
    station : str
        The station name where the data should be replaced.
    variable : str
        The variable name to modify.
    value : numeric or str
        The value to set.

    Returns:
    --------
    xr.Dataset
        Dataset with updated values.
    """
    _require_variable(ds, variable)
    _require_station(ds, station)

    ds[variable].loc[dict(STATION=station)] = value

    return ds


# --------------------------------------------------------------------------- #
# Coordinates and the mapping between graph nodes and stations
# --------------------------------------------------------------------------- #
def add_lonlat_to_xr_dataset(ds, x="X", y="Y", epsg_in=None):
    if "STATION" not in list(ds.coords):
        raise ValueError('The dataset does not have a "STATION"-coordinate')
    epgs_in_ds = ("EPSG" in list(ds.coords))
    if epsg_in is None and not epgs_in_ds:
        raise ValueError('The dataset does not have a "EPSG"-coordinate, while no epsg_in-parameter has been given to the function')

    lon = np.empty(ds.sizes["STATION"])
    lat = np.empty(ds.sizes["STATION"])

    for i in range(ds.sizes["STATION"]):
        if epgs_in_ds:
            epsg_code = ds["EPSG"].isel(STATION=i).item()
            if not isinstance(epsg_code, str):
                epsg_in = f"EPSG:{epsg_code}"
            elif "EPSG" not in epsg_code:
                epsg_in = "EPSG:"+epsg_code
            else:
                epsg_in = epsg_code

        transformer = Transformer.from_crs(epsg_in, "EPSG:4326", always_xy=True)
        x_val = ds[x].isel(STATION=i).item()
        y_val = ds[y].isel(STATION=i).item()
        lon[i], lat[i] = transformer.transform(x_val, y_val)

    ds = ds.assign_coords(LON=("STATION", lon),LAT=("STATION", lat))
    return ds


def add_closest_node_to_xr_dataset(ds, graph, lon="LON", lat="LAT"):
    closest_node_per_location = []
    for i in range(ds.sizes["STATION"]):
        lon_val = ds[lon].isel(STATION=i).item()
        lat_val = ds[lat].isel(STATION=i).item()
        point = Point(lon_val,lat_val)
        closest_node_per_location.append(get_closest_node_to_geometry(graph, point))
    stations = ds["STATION"].values
    ds = ds.assign_coords(NAME=("STATION", stations))
    ds["STATION"] = closest_node_per_location
    return ds


def precompute_station_mapping(hydromanager, graph):

    stations = hydromanager.hydrodynamic_data["STATION"].values

    station_cache = {}

    for station in stations:

        if isinstance(station, tuple):
            for node in station:
                station_cache.setdefault(node, station)

        elif isinstance(station, (int, np.integer, str)):
            station_cache.setdefault(station, station)

    # Keep only nodes present in the graph
    graph_nodes = set(graph.nodes)

    hydromanager.station_cache = {
        node: station
        for node, station in station_cache.items()
        if node in graph_nodes
    }
