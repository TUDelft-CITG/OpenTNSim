import bisect
import math
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import pyproj
import datetime
from dataclasses import dataclass
from scipy.interpolate import interp1d, CubicSpline
from scipy.signal import find_peaks
import xarray as xr

from opentnsim.environment.mixins.hydrodynamics import HydrodynamicDataManager
from opentnsim.environment.utils import get_water_depth, get_governing_current_velocity, find_station
from opentnsim.graph.calculations import transform_geometry, transform_route_geometry
from opentnsim.graph.utils import (
    get_sailing_time, 
    get_sailing_information_on_edge_to_distance_on_another_edge, 
    node_path_to_edge_path,
    get_shortest_route,
)
from opentnsim.port.utils import find_waterways_to_be_passed, get_waterway_orientation


def calculate_total_waiting_time_of_events(waiting_events):
    total_waiting_time = 0.
    if waiting_events is not None and len(waiting_events):
        total_waiting_time = sum(waiting_events.values())
    return total_waiting_time


def calculate_minimum_waiting_time_for_tidal_window(
    vessel, tidal_windows, time_start=None
):
    if time_start is None:
        time_start = pd.Timestamp(
            datetime.datetime.fromtimestamp(vessel.env.now)
        )

    minimum_tidal_waiting_time = pd.Timedelta(seconds=0)

    for window in tidal_windows:

        # Start time falls within an available tidal window
        if window[0] <= time_start <= window[1]:
            return pd.Timedelta(seconds=0)

        # Window has already passed
        if window[1] < time_start:
            continue

        # First future tidal window
        if window[0] > time_start:
            return window[0] - time_start

    return minimum_tidal_waiting_time


def calculate_inerpolated_water_levels_over_network(graph, hydrodynamic_data, method = 'nearest'):
    geod = pyproj.Geod(ellps="WGS84")
    distances_to_measurement_stations = pd.DataFrame(columns=(hydrodynamic_data.STATION.values))
    stations = hydrodynamic_data.STATION.values
    for node in graph.nodes:
        node_info = graph.nodes[node]
        geometry = node_info['geometry']
        longitude, latitude = geometry.coords.xy
        distances_to_station_m = []
        for station_meas, (_, geometry_meas) in zip(stations, hydrodynamic_data.attrs.items()):
            longitude_meas, latitude_meas = geometry_meas.coords.xy
            _, _, distance_to_station_m = geod.inv(longitude, latitude, longitude_meas, latitude_meas)
            distances_to_station_m.append(distance_to_station_m[0])
        distances_to_measurement_stations.loc[node, :] = distances_to_station_m

    distances_to_measurement_stations['distance_min'] = distances_to_measurement_stations.min(axis=1)
    interpolatable_nodes = distances_to_measurement_stations[distances_to_measurement_stations['distance_min'] < 50000]

    if method == 'nearest':
        node_arrays = {}
        nearest_df = interpolatable_nodes.drop(columns="distance_min").idxmin(axis=1)
        nearest_station = nearest_df.to_dict()
        for node, station in nearest_station.items():
            node_arrays[node] = hydrodynamic_data['Water level'].sel({'STATION': station})
        hydrodynamic_data_nodes = xr.concat(list(node_arrays.values()), dim='STATION')
        hydrodynamic_data_nodes = hydrodynamic_data_nodes.transpose('TIME', 'STATION')


    elif method == 'weighted':
        dist = interpolatable_nodes[stations]
        power = 2

        weights = 1 / dist ** power
        weights_df = weights.div(weights.sum(axis=1), axis=0)

        weights_xr = xr.DataArray(
            weights_df.values,
            dims=("Node", "STATION"),
            coords={"Node": weights.index, "STATION": weights.columns}
        )

        hydrodynamic_data_nodes = xr.dot(hydrodynamic_data['Water level'], weights_xr, dims="STATION")
        hydrodynamic_data_nodes = hydrodynamic_data_nodes.rename({'Node': 'STATION'})
    hydrodynamic_data = xr.Dataset()
    hydrodynamic_data['Water level'] = hydrodynamic_data_nodes
    return hydrodynamic_data

def calculate_depth_values_over_route(env, node_start, node_stop, offset = 500):
    hydromanager = HydrodynamicDataManager()
    hydrodynamic_data = hydromanager.hydrodynamic_data
    if hydrodynamic_data is None:
        water_depth_data = None
        time = np.array([env.simulation_start, env.simulation_stop])
    else:
        water_depth_data = hydrodynamic_data['Water level'] - hydrodynamic_data['Nautical depth']
        time = water_depth_data.TIME.values
    route = get_shortest_route(env.graph, node_start, node_stop)
    transformed_geometry = transform_route_geometry(env, node_start, node_stop)
    node_distances = {}
    node_water_depths = {}
    node_times = {}
    for index,node in enumerate(route):
        offset_applied = 0.
        if not index:
            offset_applied = offset
        elif index == len(route)-1:
            offset_applied = - offset
        transformed_node = transform_geometry(env.graph.nodes[node]['geometry'])
        distance_to_node = transformed_geometry.project(transformed_node)

        water_depth_values = np.ones(time.size)*np.nan
        if water_depth_data is not None and node in water_depth_data.STATION.values:
            water_depth_values = water_depth_data.sel({'STATION': node}).values
            
        node_water_depths[node] = water_depth_values
        node_times[node] = time
        node_distances[node] = np.ones(len(node_water_depths[node])) * distance_to_node + offset_applied + 0.001

        infrastructure = None
        if 'Anchorage' in env.graph.nodes[node].keys():
            infrastructure = env.graph.nodes[node]['Anchorage'][0]
        elif 'Berth' in env.graph.nodes[node].keys():
            infrastructure = env.graph.nodes[node]['Berth'][0]

        if infrastructure is None:
            continue

        if not index:
            boundary_offsets = np.array([-offset, offset]) - 0.001
        else:
            boundary_offsets = np.array([-offset, offset]) + 0.001

        for boundary,boundary_offset in enumerate(boundary_offsets):
            if isinstance(node, str):
                boundary = str(boundary)

            boundary_water_depths = np.ones(time.size)*np.nan
            if water_depth_data is not None and node in water_depth_data.STATION.values:
                boundary_water_depths = hydrodynamic_data['Water level'].sel({'STATION': node}).values + infrastructure.depth
                
            node_water_depths[node + boundary] = boundary_water_depths
            node_distances[node + boundary] = np.ones(len(node_water_depths[node + boundary])) * distance_to_node + boundary_offset
            node_times[node + boundary] = time

    return node_distances, node_times, node_water_depths


def calculate_interpolated_depth_values(env, node_start, node_stop, ddistance=1000, offset=500):
    node_distances, node_times, node_water_depths = calculate_depth_values_over_route(env, node_start, node_stop, offset)
    node_distances = np.concatenate(list(node_distances.values()))
    node_times = np.concatenate(list(node_times.values()))
    node_water_depths = np.concatenate(list(node_water_depths.values()))

    node_times, time_idx = np.unique(node_times, return_inverse=True)
    node_times_num = mdates.date2num(node_times)

    interpolated_distance = np.linspace(node_distances.min(), node_distances.max(), ddistance)  # horizontal resolution
    interpolated_depth = np.full((len(node_times), len(interpolated_distance)), np.nan)

    for i, y_val in enumerate(node_times):
        mask = time_idx == i
        node_distances_idx = node_distances[mask]
        node_water_depths_idx = node_water_depths[mask]

        if len(node_distances_idx) < 2:
            continue

        idx = np.argsort(node_distances_idx)
        f = interp1d(node_distances_idx[idx], node_water_depths_idx[idx], kind='linear',
                     bounds_error=False, fill_value=np.nan)

        interpolated_depth[i, :] = f(interpolated_distance)

    return interpolated_distance, node_times_num, interpolated_depth


def calculate_vertical_tidal_windows(vessel, route, time_start, time_end, delay=0):
    """Function: calculates the windows available to sail-in and -out of the port given the
      vertical tidal restrictions according to the tidal window policy.

    Input:
        - vessel: an identity which is Identifiable, Movable, and Routable, and has VesselProperties
        - route: a list of strings of node names that resemble the route that the vessel is planning
          to sail (can be different than vessel.route)
        - sailing_time_correction: a bool that indicates whether the calculation should correct for
          sailing_speed (dynamic calculation) or not (static calculation)

    """
    vertical_tidal_accessibility = pd.DataFrame(columns=["Limit", "Accessibility"])
    net_ukcs, required_water_depth_per_node = calculate_minimum_available_water_depth_along_route(vessel, route, time_start, time_end, delay)
    time_net_ukc = net_ukcs.index.to_numpy()
    net_ukc = net_ukcs["min_net_ukc"].to_numpy()

    # Determine zero crossings
    diff_sign = np.diff(np.sign(net_ukc))
    negative_to_positive = np.where(diff_sign > 0)[0] + 1
    positive_to_negative = np.where(diff_sign < 0)[0]
    crossing_events = (
        [(time_net_ukc[i] - pd.Timedelta(seconds = 30), "Accessible") for i in negative_to_positive]
        + [(time_net_ukc[i] + pd.Timedelta(seconds = 30), "Inaccessible") for i in positive_to_negative]
    )
    crossing_events.sort(key=lambda x: x[0])
    for root, status in crossing_events:
        vertical_tidal_accessibility.loc[root, :] = [0, status]

    # Default values
    vertical_tidal_accessibility = vertical_tidal_accessibility.sort_index()
    if vertical_tidal_accessibility.empty:
        if not len(net_ukc) or np.max(net_ukc) < 0.0:
            vertical_tidal_accessibility.loc[time_start, :] = [0, "Inaccessible"]
            vertical_tidal_accessibility.loc[time_end, :] = [0,"Inaccessible",]
            if pd.Timestamp(time_end) >= vessel.env.simulation_stop:
                vertical_tidal_accessibility.loc[time_end, :] = [0,"Accessible",]
                vertical_tidal_accessibility.loc[time_end + np.timedelta64(1,'h'), :] = [0,"Inaccessible",]
        else:
            vertical_tidal_accessibility.loc[time_start, :] = [0, "Accessible"]
            vertical_tidal_accessibility.loc[time_end, :] = [0, "Accessible"]
    else:
        time_0 = vertical_tidal_accessibility.iloc[0].name
        time_1 = vertical_tidal_accessibility.iloc[-1].name
        if time_0 <= time_start:
            time_start = time_0 - pd.Timedelta(hours=1)
        if time_1 >= time_end:
            time_end = time_1 + pd.Timedelta(hours=1)

        if vertical_tidal_accessibility.iloc[0].Accessibility == "Inaccessible":
            vertical_tidal_accessibility.loc[time_start, :] = [0,"Accessible",]
        else:
            vertical_tidal_accessibility.loc[time_start, :] = [0,"Inaccessible",]
        vertical_tidal_accessibility = vertical_tidal_accessibility.sort_index()
        if vertical_tidal_accessibility.iloc[-1].Accessibility == "Inaccessible":
            vertical_tidal_accessibility.loc[time_end, :] = [0, "Accessible",]
        else:
            vertical_tidal_accessibility.loc[time_end, :] = [0," Inaccessible",]
        
    # Return the sail-in or -out-times given the vertical tidal restrictions over the route of the vessel
    vertical_tidal_accessibility = vertical_tidal_accessibility.sort_index()
    vertical_tidal_accessibility["Condition"] = "Water level"
    vertical_tidal_windows = [[window_start[0], window_end[0]] for window_start, window_end in zip(vertical_tidal_accessibility.iloc[:-1].iterrows(), vertical_tidal_accessibility.iloc[1:].iterrows()) if window_start[1].Accessibility == "Accessible"]
    return vertical_tidal_accessibility, vertical_tidal_windows, net_ukcs, required_water_depth_per_node


# Functions used to calculate the sail-in-times for a specific vessel
def determine_tidal_window_restriction(vessel, route, specifications, node, delay=0):
    """Function: determines which tidal window restriction applies to the vessel at the specific node

    Input:
        - vessel: an identity which is Identifiable, Movable, and Routable, and has VesselProperties
        - route: a list of strings of node names that resemble the route that the vessel is planning
        to sail (can be different than vessel.route)
        - specifications: the specific data regarding the properties for which the restriction holds
        - node: a string that defines the node of the tidal window restriction

    """

    # Predefined bool
    boolean = True
    no_tidal_window = True
    # Determining if and which restriction applies for the vessel by looping over the restriction class
    for restriction_class in enumerate(specifications[0]):
        # - if restriction does not apply to vessel because it is for vessels sailing in the opposite
        # direction: continue loop
        if vessel.bound != specifications[2][restriction_class[0]]:
            continue
        if specifications[5][restriction_class[0]] != [] and (
            (specifications[5][restriction_class[0]][0] not in route)
            or (specifications[5][restriction_class[0]][1] not in route)
        ):
            continue
        # - else: looping over the restriction criteria
        for restriction_type in enumerate(restriction_class[1]):
            # - if previous condition is not met and there are no more restriction criteria and the previous
            #  condition has an 'AND' boolean statement: continue loop

            if (
                not boolean
                and restriction_type[0] == len(restriction_class[1]) - 1
                and specifications[4][restriction_class[0]][restriction_type[0] - 1] == "and"
            ):
                continue
            # - if previous condition is not met and there are more restriction criteria and the next condition
            # has an 'AND' boolean statement: continue loop
            if (
                not boolean
                and restriction_type[0] != len(restriction_class[1]) - 1
                and specifications[4][restriction_class[0]][restriction_type[0]] == "and"
            ):
                continue
            # - if previous condition is not met and the next condition has an 'OR' boolean statement:
            # continue loop with predefined boolean
            if (
                not boolean
                and restriction_type[0] != len(restriction_class[1]) - 1
                and specifications[4][restriction_class[0]][restriction_type[0]] == "or"
            ):
                boolean = True
                continue

            # Extracting the correct vessel property for the restriction type
            if restriction_type[1].find("Length") != -1:
                value = getattr(vessel, "L")
            if restriction_type[1].find("Draught") != -1:
                value = getattr(vessel, "T")
            if restriction_type[1].find("Beam") != -1:
                value = getattr(vessel, "B")
            if restriction_type[1].find("UKC") != -1:
                value, _, _, _, _, _, _ = calculate_ukc_clearance(vessel, node, delay)
                value = value[0]
            if restriction_type[1].find("Type") != -1:
                value = getattr(vessel, "type")
            # Determine if the value for the property satisfies the condition of the restriction type
            df = pd.DataFrame({"Value": [value], "Restriction": [specifications[1][restriction_class[0]][restriction_type[0]]]})
            boolean = df.eval("Value" + specifications[3][restriction_class[0]][restriction_type[0]] + "Restriction")[0]

            # - if condition is not met: continue loop
            if not boolean and restriction_type[0] != len(restriction_class[1]) - 1:
                continue

            # - if one of the conditions is met and the restriction contains an 'OR' boolean statement:
            if (
                boolean
                and restriction_type[0] != len(restriction_class[1]) - 1
                and specifications[-1][restriction_class[0]][restriction_type[0]] == "or"
            ):
                no_tidal_window = False
                break
            # - elif all the conditions are met and the restriction contains solely 'AND' boolean statements:
            elif boolean and restriction_type[0] == len(restriction_class[1]) - 1:
                no_tidal_window = False
                break

        # - if condition is met: break the loop
        if boolean is True:
            break

        # - else: restart the loop with predefined bool
        else:
            boolean = True

    return restriction_class[0], no_tidal_window


def calculate_horizontal_tidal_window(vessel,
                                      time_start_index,
                                      time_end_index,
                                      critical_limits=None,
                                      cross_current_limit_dataframe=None,
                                      flood=True,
                                      ebb=True,
                                      decreasing=False):
    if critical_limits is None:
        critical_limits = []
    if cross_current_limit_dataframe is None:
        cross_current_limit_dataframe = pd.DataFrame()
    hydromanager = HydrodynamicDataManager()
    hydrodynamic_data = hydromanager.hydrodynamic_data
    station = hydrodynamic_data.STATION.values
    delta_time = (hydrodynamic_data.TIME.values[1] - hydrodynamic_data.TIME.values[0])
    time_start_index = np.max([0,time_start_index - int(np.timedelta64(12, "h") / delta_time)])
    currents_time = hydrodynamic_data.TIME.values[time_start_index:time_end_index]
    currents_data, _ = get_governing_current_velocity(vessel, station, time_start_index, time_end_index)
    index_prev_root = 0
    roots = CubicSpline(currents_time, currents_data).roots()
    roots = [root for root in roots if root >= currents_time[0].astype(float) and root <= currents_time[-1].astype(float)]
    times_horizontal_tidal_period = []
    for root in roots:
        root = pd.Timestamp(root).to_datetime64()
        index_current_root = bisect.bisect_right(currents_time, root) - 2
        if index_current_root == -1:
            index_current_root = index_current_root + 1
        if len(currents_data[index_prev_root:index_current_root]) == 0:
            continue
        cvel_diff_cross = currents_data[index_current_root + 1] - currents_data[index_current_root - 1]
        if cvel_diff_cross < 0:
            times_horizontal_tidal_period.append([root, "Ebb Start"])
            index_prev_root = index_current_root
        elif cvel_diff_cross > 0:
            times_horizontal_tidal_period.append([root, "Flood Start"])
            index_prev_root = index_current_root

    tidal_periods = [condition for condition in times_horizontal_tidal_period if condition[0] <= currents_time[-1]]
    currents_time = np.append(currents_time, np.array([tide[0] for tide in tidal_periods if tide[0] not in currents_time], dtype="datetime64[ns]"))
    currents_data = [abs(value) for value in currents_data]
    currents_data = np.append(currents_data, -999 * np.ones(len(tidal_periods)))
    currents_time, currents_data = [np.array(data) for data in zip(*sorted(zip(currents_time, currents_data)))]
    # Find the intersection points with critical current velocity
    current_intersections = []
    if isinstance(cross_current_limit_dataframe, pd.DataFrame) and not cross_current_limit_dataframe.empty:
        critical_limit = np.interp(
            currents_time.astype("float"),
            cross_current_limit_dataframe.index.to_numpy().astype("float"),
            cross_current_limit_dataframe.Limit.to_numpy(),
        )
        idx = np.argwhere(np.diff(np.sign(critical_limit - currents_data))).flatten()
        roots = currents_time[idx]
        current_intersections.extend(roots.astype(dtype="datetime64[ns]"))
        critical_current_velocity = np.interp(
            np.array(current_intersections).astype("float"), currents_time.astype("float"), critical_limit
        )
        horizontal_tidal_accessibility = pd.DataFrame(
            data=critical_current_velocity, columns=["Limit"], index=current_intersections
        )
    elif isinstance(critical_limits, list):
        critical_current_velocity = []
        for critical_limit in critical_limits:
            idx = np.argwhere(
                np.diff(np.sign([current_velocity - critical_limit for current_velocity in currents_data]))
            ).flatten()
            roots = currents_time[idx]
            current_intersections.extend(roots.astype(dtype="datetime64[ns]"))
            critical_current_velocity.extend(np.ones(len(roots)) * critical_limit)
        horizontal_tidal_accessibility = pd.DataFrame(
            data=critical_current_velocity, columns=["Limit"], index=current_intersections
        )
    horizontal_tidal_accessibility = horizontal_tidal_accessibility.sort_index()

    # Determine the tidal period of the found interpolation points
    horizontal_tidal_accessibility["Period"] = ""
    horizontal_tidal_accessibility["Period_nr"] = -999
    for period_nr, (tidal_period_start, tidal_period_end) in enumerate(zip(tidal_periods[:-1], tidal_periods[1:])):
        tidal_period = tidal_period_start[1].split(" ")[0]
        if tidal_period == "Rising":
            tidal_period = "Flood"
        if tidal_period == "Falling":
            tidal_period = "Ebb"
        tidal_period_start = tidal_period_start[0]
        tidal_period_end = tidal_period_end[0]
        horizontal_tidal_accessibility.loc[
            horizontal_tidal_accessibility[
                (horizontal_tidal_accessibility.index >= tidal_period_start)
                & (horizontal_tidal_accessibility.index <= tidal_period_end)
            ].index,
            "Period",
        ] = tidal_period
        horizontal_tidal_accessibility.loc[
            horizontal_tidal_accessibility[
                (horizontal_tidal_accessibility.index >= tidal_period_start)
                & (horizontal_tidal_accessibility.index <= tidal_period_end)
            ].index,
            "Period_nr",
        ] = period_nr
    horizontal_tidal_accessibility["Period_nr"] = horizontal_tidal_accessibility["Period_nr"].astype(int)

    # Filter the found interpolation points: remove from errors
    # (multiple interpolated numbers and flood/ebb values if not required)
    if decreasing:
        selected_horizontal_tidal_accessibility = pd.DataFrame(columns=horizontal_tidal_accessibility.columns)
        if flood:
            selected_horizontal_tidal_accessibility = pd.concat(
                [
                    selected_horizontal_tidal_accessibility,
                    horizontal_tidal_accessibility[horizontal_tidal_accessibility.Period == "Flood"],
                ]
            )
        if ebb:
            selected_horizontal_tidal_accessibility = pd.concat(
                [
                    selected_horizontal_tidal_accessibility,
                    horizontal_tidal_accessibility[horizontal_tidal_accessibility.Period == "Ebb"],
                ]
            )
        horizontal_tidal_accessibility = selected_horizontal_tidal_accessibility.sort_index()
        horizontal_tidal_accessibility = horizontal_tidal_accessibility.loc[
            horizontal_tidal_accessibility.index.drop_duplicates(keep=False)
        ]

    # Correct the found interpolation points
    if decreasing:
        tide_number = horizontal_tidal_accessibility.iloc[0]["Period_nr"]
        number_of_tidal_periods = horizontal_tidal_accessibility.iloc[-1]["Period_nr"]
        end_time_windows = []
        for period_nr in [
            idx for idx, count in horizontal_tidal_accessibility.value_counts("Period_nr").items() if count == 2
        ]:
            sub_df = horizontal_tidal_accessibility[horizontal_tidal_accessibility.Period_nr == period_nr]
            end_time_windows.append(tidal_periods[period_nr + 1][0] - sub_df.iloc[-1].name)
        mean_end_time_window = np.mean(end_time_windows)
        missing_tides = set(list(np.arange(tide_number, number_of_tidal_periods, 2))) - set(
            list(dict.fromkeys(horizontal_tidal_accessibility[horizontal_tidal_accessibility.Period == "Flood"].Period_nr))
        )
        for tide_index in missing_tides:
            starting_time = np.datetime64(tidal_periods[tide_index][0])
            closing_time = np.datetime64(tidal_periods[tide_index + 1][0] - mean_end_time_window)
            next_index = bisect.bisect_right(currents_time, closing_time)
            previous_index = next_index - 1
            current_velocity = np.interp(
                closing_time,
                [currents_time[previous_index], currents_time[next_index]],
                [currents_data[previous_index], currents_data[next_index]],
            )
            horizontal_tidal_accessibility.loc[starting_time, :] = [0, "Flood", tide_index]
            horizontal_tidal_accessibility.loc[closing_time, :] = [current_velocity, "Flood", tide_index]

        for period_nr, count in [
            (idx, count) for idx, count in horizontal_tidal_accessibility.value_counts("Period_nr").items() if count != 2
        ]:
            if count == 1:
                for iloc, (loc, info) in enumerate(
                    horizontal_tidal_accessibility[horizontal_tidal_accessibility.Period_nr == period_nr].iterrows()
                ):
                    if not iloc % 2 and info.Limit != np.max(critical_limits):
                        starting_time = np.datetime64(tidal_periods[info.Period_nr][0])
                        horizontal_tidal_accessibility.loc[starting_time] = info
                        horizontal_tidal_accessibility.loc[starting_time, "Limit"] = np.max(critical_limits)
                        break
            else:
                horizontal_tidal_accessibility = horizontal_tidal_accessibility.drop(
                    horizontal_tidal_accessibility[
                        (horizontal_tidal_accessibility.Period_nr == period_nr)
                        & (horizontal_tidal_accessibility.Limit == np.max(critical_limits))
                    ].index[:-1]
                )
                horizontal_tidal_accessibility = horizontal_tidal_accessibility.drop(
                    horizontal_tidal_accessibility[
                        (horizontal_tidal_accessibility.Period_nr == period_nr)
                        & (horizontal_tidal_accessibility.Limit == np.min(critical_limits))
                    ].index[:-1]
                )
                if len(horizontal_tidal_accessibility[horizontal_tidal_accessibility.Period_nr == period_nr]) < 2:
                    for iloc, (loc, info) in enumerate(
                        horizontal_tidal_accessibility[horizontal_tidal_accessibility.Period_nr == period_nr].iterrows()
                    ):
                        if not iloc % 2 and info.Limit != np.max(critical_limits):
                            starting_time = np.datetime64(tidal_periods[info.Period_nr][0])
                            horizontal_tidal_accessibility.loc[starting_time] = info
                            horizontal_tidal_accessibility.loc[starting_time, "Limit"] = np.max(critical_limits)
                            break

    else:
        for period_nr in [
            idx for idx, count in horizontal_tidal_accessibility.value_counts("Period_nr").items() if count % 2
        ]:
            for loc, info in horizontal_tidal_accessibility[
                horizontal_tidal_accessibility.Period_nr == period_nr
            ].iterrows():
                if (
                    currents_data[list(currents_time).index(loc) - 1] < info.Limit
                    and currents_data[list(currents_time).index(loc) + 1] < info.Limit
                ):
                    horizontal_tidal_accessibility[loc + np.timedelta64(1, "ns")] = info
                    break

    horizontal_tidal_accessibility = horizontal_tidal_accessibility.sort_index()
    horizontal_tidal_accessibility = horizontal_tidal_accessibility[horizontal_tidal_accessibility.Period_nr != -999]
    # Add accessibility information to intersection points
    if not horizontal_tidal_accessibility.empty:
        if not decreasing:
            horizontal_tidal_accessibility.loc[list(horizontal_tidal_accessibility.index)[1::2], "Accessibility"] = (
                "Accessible"
            )
            horizontal_tidal_accessibility.loc[list(horizontal_tidal_accessibility.index)[::2], "Accessibility"] = (
                "Inaccessible"
            )
            limiting_currents = np.interp(
                horizontal_tidal_accessibility.index.to_numpy().astype(float),
                cross_current_limit_dataframe.index.to_numpy().astype(float),
                cross_current_limit_dataframe.Limit.to_numpy(),
            )
            horizontal_tidal_accessibility["Accessibility"] = [
                "Accessible" if interpcur < limit else accessibility
                for accessibility, interpcur, limit in zip(
                    horizontal_tidal_accessibility.Accessibility.to_numpy(),
                    horizontal_tidal_accessibility.Limit.to_numpy(),
                    limiting_currents,
                )
            ]
            horizontal_tidal_accessibility["Limit"] = [
                0 if interpcur < limit else limit
                for interpcur, limit in zip(horizontal_tidal_accessibility.Limit.to_numpy(), limiting_currents)
            ]
            horizontal_tidal_accessibility = horizontal_tidal_accessibility[horizontal_tidal_accessibility.Limit != -1.0]
        else:
            horizontal_tidal_accessibility.loc[list(horizontal_tidal_accessibility.index)[1::2], "Accessibility"] = (
                "Inaccessible"
            )
            horizontal_tidal_accessibility.loc[list(horizontal_tidal_accessibility.index)[::2], "Accessibility"] = (
                "Accessible"
            )
        horizontal_tidal_accessibility["Condition"] = "Current velocity"
        horizontal_tidal_accessibility = horizontal_tidal_accessibility[["Limit", "Condition", "Accessibility"]]

    return horizontal_tidal_accessibility, station

def calculate_horizontal_tidal_windows(vessel, route, time_start, time_end, delay=0):
    # Start calculation
    horizontal_tidal_restriction_nodes = []
    horizontal_tidal_restriction_stations = []
    window_specifications = []
    horizontal_tidal_accessibility = pd.DataFrame(columns=["Limit", "Condition", "Accessibility"])
    horizontal_tidal_window = False
    for route_index, node_name in enumerate(route):
        if "Current_restricton" in vessel.env.graph.nodes[node_name].keys():
            horizontal_tidal_window = True
            edge_route = node_path_to_edge_path(vessel.env.graph, route[: (route_index + 1)])
            sailing_time_to_next_node, _ = get_sailing_time(vessel, edge_route)
            specifications = vessel.env.graph.nodes[node_name]["Current_restriciton"]["Specification"]
            restriction_index, no_tidal_window = determine_tidal_window_restriction(
                vessel, route, specifications, node_name, delay=delay
            )
            if no_tidal_window:
                continue
            hydrodynamic_data = vessel.env.graph.nodes[node_name]["Current_restriciton"]["Data"][restriction_index]
            cross_current_limit = vessel.env.graph.nodes[node_name]["Current_restriciton"]["Limit"][restriction_index]
            window_specifications = vessel.env.graph.nodes[node_name]["Current_restriciton"]["Type"][restriction_index]
            time_start_index = np.max([0, np.absolute(hydrodynamic_data.TIME.values - (time_start + np.timedelta64(int(delay), "s"))).argmin() - 2,])
            time_end_index = np.absolute(hydrodynamic_data.TIME.values - (time_end + np.timedelta64(int(delay), "s"))).argmin()
            if window_specifications.window_method == "Maximum":
                next_horizontal_tidal_accessibility, station = calculate_horizontal_tidal_window(
                    vessel,
                    time_start_index,
                    time_end_index,
                    hydrodynamic_data,
                    cross_current_limit_dataframe=cross_current_limit,
                )
            if window_specifications.window_method == "Point-based":
                if isinstance(window_specifications.current_velocity_values["Flood"], list) and not isinstance(
                    window_specifications.current_velocity_values["Ebb"], list
                ):
                    next_horizontal_tidal_accessibility, station = calculate_horizontal_tidal_window(
                        vessel,
                        time_start_index,
                        time_end_index,
                        hydrodynamic_data,
                        critical_limits=cross_current_limit,
                        ebb=False,
                        decreasing=True,
                    )
                elif isinstance(window_specifications.current_velocity_values["Ebb"], list) and not isinstance(
                    window_specifications.current_velocity_values["Flood"], list
                ):
                    next_horizontal_tidal_accessibility, station = calculate_horizontal_tidal_window(
                        vessel,
                        time_start_index,
                        time_end_index,
                        hydrodynamic_data,
                        critical_limits=cross_current_limit,
                        flood=False,
                        decreasing=True,
                    )
                else:
                    next_horizontal_tidal_accessibility, station = calculate_horizontal_tidal_window(
                        vessel,
                        time_start_index,
                        time_end_index,
                        hydrodynamic_data,
                        critical_limits=cross_current_limit,
                        decreasing=True,
                    )

            horizontal_tidal_restriction_nodes.append(node_name)
            horizontal_tidal_restriction_stations.append(station)
            next_horizontal_tidal_accessibility_time_correction = np.timedelta64(
                int(sailing_time_to_next_node), "s"
            )
            next_horizontal_tidal_accessibility.index -= next_horizontal_tidal_accessibility_time_correction
            if horizontal_tidal_accessibility.empty:
                horizontal_tidal_accessibility = next_horizontal_tidal_accessibility
            else:
                horizontal_tidal_accessibility = calculate_combined_tidal_windows(
                    horizontal_tidal_accessibility, next_horizontal_tidal_accessibility
                )
    if horizontal_tidal_accessibility.empty or not horizontal_tidal_window:
        horizontal_tidal_accessibility = pd.DataFrame(columns=["Limit", "Condition", "Accessibility"])
        horizontal_tidal_accessibility.loc[time_start, :] = [
            0,
            "Current velocity",
            "Accessible",
        ]
        horizontal_tidal_accessibility.loc[time_end, :] = [
            0,
            "Current velocity",
            "Accessible",
        ]
    else:
        time_0 = horizontal_tidal_accessibility.iloc[0].name
        time_1 = horizontal_tidal_accessibility.iloc[-1].name
        if time_0 <= time_start:
            time_start = time_0 - pd.Timedelta(hours=1)
        if time_1 >= time_end:
            time_end = time_1 + pd.Timedelta(hours=1)
        if horizontal_tidal_accessibility.iloc[0].Accessibility == "Inaccessible":
            horizontal_tidal_accessibility.loc[time_start, :] = [
                0,
                "Current velocity",
                "Accessible",
            ]
        else:
            horizontal_tidal_accessibility.loc[time_start, :] = [
                0,
                "Current velocity",
                "Inaccessible",
            ]
        if horizontal_tidal_accessibility.iloc[-1].Accessibility == "Inaccessible":
            horizontal_tidal_accessibility.loc[time_end, :] = [
                0,
                "Current velocity",
                "Accessible",
            ]
        else:
            horizontal_tidal_accessibility.loc[time_end, :] = [
                0,
                "Current velocity",
                "Inaccessible",
            ]

    horizontal_tidal_accessibility = horizontal_tidal_accessibility.sort_index()
    horizontal_tidal_windows = [
        [window_start[0], window_end[0]]
        for window_start, window_end in zip(
            horizontal_tidal_accessibility.iloc[:-1].iterrows(), horizontal_tidal_accessibility.iloc[1:].iterrows()
        )
        if window_start[1].Accessibility == "Accessible"
    ]

    return (
        horizontal_tidal_accessibility,
        horizontal_tidal_windows,
        horizontal_tidal_restriction_nodes,
        horizontal_tidal_restriction_stations,
        window_specifications,
    )

def calculate_combined_tidal_windows(tidal_window_1, tidal_window_2):
    tidal_accessibility = pd.concat([tidal_window_1,tidal_window_2],axis=1)
    with pd.option_context("future.no_silent_downcasting", True):
        tidal_accessibility = tidal_accessibility.ffill().infer_objects(copy=False)
    tidal_accessibility = tidal_accessibility.sort_index()
    tidal_accessibility_limit = [limit_1 if not math.isnan(limit_1) else limit_2 for limit_1, limit_2 in tidal_accessibility.Limit.to_numpy()]
    tidal_accessibility_condition = [condition_1 if isinstance(condition_1, str) else condition_2 for condition_1, condition_2 in tidal_accessibility.Condition.to_numpy()]
    tidal_accessibility_accessibility = ["Accessible" if accessibility_1 == accessibility_2 and accessibility_1 == "Accessible" else "Inaccessible" for accessibility_1, accessibility_2 in tidal_accessibility.Accessibility.to_numpy()]
    tidal_accessibility = tidal_accessibility.drop(["Limit", "Condition", "Accessibility"], axis=1)
    tidal_accessibility["Limit"] = tidal_accessibility_limit
    tidal_accessibility["Condition"] = tidal_accessibility_condition
    tidal_accessibility["Accessibility"] = tidal_accessibility_accessibility
    accessible_indexes = [idx for idx, accessibility in enumerate((tidal_accessibility.Accessibility == "Accessible").to_numpy()) if accessibility]
    inaccessible_indexes = [idx for idx, inaccessibility in enumerate((tidal_accessibility.Accessibility == "Inaccessible").to_numpy()) if inaccessibility]
    tidal_window_indexes = np.sort(np.append(accessible_indexes, inaccessible_indexes))
    tidal_accessibility = tidal_accessibility.iloc[tidal_window_indexes]
    return tidal_accessibility


def calculate_minimum_available_water_depth_along_route(
    vessel, route, time_start, time_end, delay=0
):
    """Calculate the minimum available water depth along the route over time."""
    hydromanager = HydrodynamicDataManager()

    time_array = hydromanager.get_time_array()

    # Determine time indices
    time_start_ns = np.datetime64(
        time_start + np.timedelta64(int(delay), "s"), "ns"
    ).astype(np.int64)

    time_end_ns = np.datetime64(
        time_end + np.timedelta64(int(delay), "s"), "ns"
    ).astype(np.int64)

    time_start_index = max(
        0,
        np.abs(time_array - time_start_ns).argmin() - 2,
    )

    time_end_index = np.abs(
        time_array - time_end_ns
    ).argmin()

    times = time_array[time_start_index:time_end_index]

    if len(times) < 2:
        return pd.DataFrame(columns = ['min_net_ukc']), {}

    t_step = (times[1] - times[0]) / 1e9

    edge_route = node_path_to_edge_path(
        vessel.env.graph, route
    )

    required_depths_per_node = {}

    net_ukc_columns = []
    net_ukc_indices = []
    net_ukc_names = []

    def shift_ukc(values, shift):
        """Equivalent to pandas Series.shift(-shift), preserving NaN padding."""

        n = len(values)
        shifted = np.full(n, np.nan, dtype=float)

        if shift >= 0:
            if shift < n:
                shifted[:n-shift] = values[shift:]
        else:
            shift = -shift
            if shift < n:
                shifted[shift:] = values[:n-shift]

        return shifted

    def calculate_node_ukc(
        station,
        required_depth,
        sailing_time,
    ):
        """Calculate time-corrected UKC for a station."""

        time_correction_index = int(
            np.round(sailing_time.total_seconds() / t_step)
        )

        time_end_index_node = min(
            len(time_array),
            time_end_index + time_correction_index,
        )

        indices = np.arange(
            time_start_index,
            time_end_index_node,
        )

        water_depth = hydromanager.get_water_depth(
            station,
            time_start_index,
            time_end_index_node,
        )

        net_ukc_node = water_depth - required_depth

        shifted = shift_ukc(
            net_ukc_node,
            time_correction_index,
        )

        return shifted, indices

    def process_station(
        station,
        node,
        edge,
        edge_route_to_node,
        required_water_depth,
        distance_to_restriction,
    ):
        sailing_time_to_next_node, _ = (
            get_sailing_information_on_edge_to_distance_on_another_edge(
                vessel,
                edge_route_to_node,
                distance_to_be_sailed_on_last_edge=distance_to_restriction,
                return_dataframe=False,
            )
        )

        shifted, indices = calculate_node_ukc(
            station,
            required_water_depth[0],
            sailing_time_to_next_node,
        )

        net_ukc_columns.append(shifted)
        net_ukc_indices.append(indices)
        net_ukc_names.append(node)

    # Process each edge along the route
    for edge_route_index, edge in enumerate(edge_route):

        edge_rev = (edge[1], edge[0]) + edge[2:]

        node_start, node_stop = edge[:2]

        station = find_station(node_start)

        if station is None:
            station = find_station(node_stop)

        if station is None:
            continue

        if (
            isinstance(station, tuple)
            and station != edge
            and station != edge_rev
        ):
            continue

        edge_route_to_node = edge_route[:edge_route_index + 1]

        (
            _, _, _, required_water_depth, _,
            distance_to_restriction
        ) = calculate_ukc_clearance(vessel, edge, delay)

        if required_water_depth is None:
            continue

        # Update required depths per node
        for node, required_depth in zip(
            edge[:2], required_water_depth
        ):
            if (
                node not in required_depths_per_node
                or required_depth > required_depths_per_node[node]
            ):
                required_depths_per_node[node] = required_depth

        # Process starting node
        process_station(
            station,
            node_start,
            edge,
            edge_route_to_node,
            required_water_depth,
            distance_to_restriction,
        )

        # Process final node if it has a different station
        if edge_route_index == len(edge_route) - 1:

            final_station = find_station(node_stop)

            if final_station is not None and final_station != station:

                distance_to_restriction = (
                    vessel.env.graph.edges[edge]["length_m"]
                )

                process_station(
                    final_station,
                    node_stop,
                    edge,
                    edge_route_to_node,
                    required_water_depth,
                    distance_to_restriction,
                )

    # Assemble final DataFrame
    if net_ukc_columns:

        common_start = max(
            indices[0] for indices in net_ukc_indices
        )

        common_end = min(
            indices[-1] for indices in net_ukc_indices
        )

        if common_start > common_end:
            return pd.DataFrame(columns = ['min_net_ukc']), required_depths_per_node

        net_ukc_matrix = np.column_stack([
            values[
                common_start - indices[0]:
                common_end - indices[0] + 1
            ]
            for values, indices in zip(
                net_ukc_columns,
                net_ukc_indices,
            )
        ])

        common_times = time_array[
            common_start:common_end + 1
        ].astype("datetime64[ns]")

        # Remove timestamps where any node has unavailable UKC
        valid_rows = ~np.isnan(net_ukc_matrix).any(axis=1)

        net_ukc_matrix = net_ukc_matrix[valid_rows]
        common_times = common_times[valid_rows]

        if len(net_ukc_matrix) == 0:
            return pd.DataFrame(columns = ['min_net_ukc']), required_depths_per_node

        net_ukc = pd.DataFrame(
            net_ukc_matrix,
            index=common_times,
            columns=net_ukc_names,
        )

        net_ukc["min_net_ukc"] = np.min(
            net_ukc_matrix,
            axis=1,
        )

    else:
        net_ukc = pd.DataFrame(columns = ['min_net_ukc'])

    return net_ukc, required_depths_per_node


def estimate_required_water_depth(env, edge, draught):

    @dataclass
    class TestVessel:
        env: object
        T: float

    test_vessel = TestVessel(env=env, T=draught)

    _, _, _, required_water_depth, _, _ = calculate_ukc_clearance(
        test_vessel,
        edge
    )

    return required_water_depth

def calculate_ukc_clearance(vessel, edge, delay=0):
    """Calculate under-keel clearance for a vessel on a specific edge."""

    node_1, node_2 = edge[:2]

    graph = vessel.env.graph
    nodes = graph.nodes
    edges = graph.edges

    node_1_data = nodes[node_1]
    node_2_data = nodes[node_2]
    edge_data = edges[edge]

    MBL, _, available_water_depth = get_water_depth(
        vessel, node_1, delay
    )

    ukc_1 = 0
    ukc_2 = 0
    distance_to_restriction = 0

    # Node restrictions
    restriction = node_1_data.get("Depth_restriction")
    if restriction is not None:
        ukc_1 = next(iter(restriction.evaluate(vessel).values()))

    restriction = node_2_data.get("Depth_restriction")
    if restriction is not None:
        ukc_2 = next(iter(restriction.evaluate(vessel).values()))

    # Edge restriction overrides node restrictions
    restriction = edge_data.get("Depth_restriction")
    if restriction is not None:
        ukc_1 = ukc_2 = next(
            iter(restriction.evaluate(vessel).values())
        )
        distance_to_restriction = (
            edge_data["Depth_restriction_at_distance"](edge)
        )

    # Vessel-specific UKC
    metadata = getattr(vessel, "metadata", None)
    if metadata is not None:
        vessel_ukc = metadata.get("ukc", 0)
        ukc_1 += vessel_ukc
        ukc_2 += vessel_ukc

    # Required water depths
    draught = vessel.T

    required_water_depth_1 = draught + ukc_1
    required_water_depth_2 = draught + ukc_2

    net_ukc_1 = available_water_depth - required_water_depth_1
    net_ukc_2 = available_water_depth - required_water_depth_2

    gross_ukc = available_water_depth - draught

    return (
        (net_ukc_1, net_ukc_2),
        gross_ukc,
        available_water_depth,
        (required_water_depth_1, required_water_depth_2),
        -MBL,
        distance_to_restriction,
    )


def calculate_tidal_windows(vessel, route, time_start, time_end, delay=0):
    hydromanager = HydrodynamicDataManager()
    hydrodynamic_data = hydromanager.hydrodynamic_data
    tidal_window_results_per_waterway = []
    passing_waterways = find_waterways_to_be_passed(vessel, route) 
    for _, waterway_info in passing_waterways.iterrows():
        waterway = waterway_info.waterway
        waterway_name = waterway_info.waterway_name
        sailing_time_to_waterway = waterway_info.sailing_time_to_waterway.total_seconds()
        if waterway is not None:
            _, route_over_waterway, _ = get_waterway_orientation(waterway, vessel, route)
        else:
            route_start_index = route.index(waterway_info.start_node)
            route_stop_index = route.index(waterway_info.stop_node) + 1
            route_over_waterway = route[route_start_index:route_stop_index]

        time_start += np.timedelta64(int(sailing_time_to_waterway*10**9), 'ns')
        time_end += np.timedelta64(int(sailing_time_to_waterway*10**9), 'ns')

        time_start_index = np.max([0, np.absolute(hydrodynamic_data.TIME.values - (time_start + np.timedelta64(int(delay), "s"))).argmin() - 2, ])
        time_end_index = np.absolute(hydrodynamic_data.TIME.values - (time_end + np.timedelta64(int(delay), "s"))).argmin()
        vertical_tidal_accessibility, \
        vertical_tidal_windows, \
        net_ukcs, \
        required_water_depth_per_node = calculate_vertical_tidal_windows(vessel, route_over_waterway, time_start, time_end, delay)

        horizontal_tidal_accessibility,\
        horizontal_tidal_windows,\
        horizontal_tidal_restriction_nodes,\
        horizontal_tidal_restriction_stations,\
        window_specifications = calculate_horizontal_tidal_windows(vessel, route_over_waterway, time_start, time_end, delay)

        tidal_accessibility = calculate_combined_tidal_windows(vertical_tidal_accessibility, horizontal_tidal_accessibility)
        tidal_windows = [[window_start[0], window_end[0]] for window_start, window_end in zip(tidal_accessibility.iloc[:-1].iterrows(), tidal_accessibility.iloc[1:].iterrows()) if window_start[1].Accessibility == "Accessible"]

        tidal_window_results = {'waterway':waterway_name,
                                'time_start_index':time_start_index,
                                'time_end_index':time_end_index,
                                'route':route_over_waterway,
                                'bound':vessel.bound,
                                'draught':vessel.T,
                                'vertical_tidal_accessibility':vertical_tidal_accessibility,
                                'vertical_tidal_windows':vertical_tidal_windows,
                                'net_ukcs':net_ukcs,
                                'required_water_depth_per_node':required_water_depth_per_node,
                                'horizontal_tidal_accessibility':horizontal_tidal_accessibility,
                                'horizontal_tidal_windows':horizontal_tidal_windows,
                                'horizontal_tidal_restriction_nodes':horizontal_tidal_restriction_nodes,
                                'horizontal_tidal_restriction_stations':horizontal_tidal_restriction_stations,
                                'window_specifications':window_specifications,
                                'tidal_accessibility':tidal_accessibility,
                                'tidal_windows':tidal_windows,}
        tidal_window_results_per_waterway.append(tidal_window_results)
    tidal_window_results = pd.DataFrame(tidal_window_results_per_waterway)
    tidal_window_results = tidal_window_results.set_index("waterway")
    return tidal_window_results


def calculate_ukc_per_tidal_period(vessel, trip_index=0, duration=pd.Timedelta(days=5)):
    tidal_periods = pd.DataFrame(columns=['Time_start', 'Time_end', 'Duration', 'Peak', 'Through'])
    trip_id = vessel.trips.loc[trip_index,'trip_id']
    if trip_id not in vessel.tidal_window_calculations:
        return tidal_periods

    tidal_window_calculations = vessel.tidal_window_calculations[trip_id]
    net_ukcs = pd.DataFrame()
    for waterway_name, tidal_window_calculation in tidal_window_calculations.iterrows():
        net_ukcs.loc[:, waterway_name] = tidal_window_calculation['net_ukcs']['min_net_ukc']

    net_ukc = net_ukcs.min(axis=1)
    dt = abs(net_ukc.index.diff(-1)[0])
    tidal_duration = int(pd.Timedelta(hours = 12, minutes = 35)/(2*dt))
    tidal_signal = net_ukc.values
    time = net_ukc.index

    # Detect troughs (low tides)
    troughs, _ = find_peaks(-tidal_signal, distance = tidal_duration, prominence=0.1)

    if vessel.tidal_window_calculation_duration is not None:
        duration = vessel.tidal_window_calculation_duration

    # Calculate tidal periods (high-to-high)
    time_stop = net_ukc.index[0] + duration
    net_ukc[net_ukc.index <= time_stop]

    for index, through_index in enumerate(troughs):
        if not index:
            time_start = time[through_index]
            continue
        time_end = time[through_index]
        tidal_periods.loc[index - 1, 'Time_start'] = time_start
        tidal_periods.loc[index - 1, 'Time_end'] = time_end
        time_start = time_end

    for index, period in tidal_periods.iterrows():
        net_ukc_period = net_ukc[(net_ukc.index > period.Time_start) & (net_ukc.index < period.Time_end)]
        tidal_periods.loc[index, 'Duration'] = period.Time_end - period.Time_start
        tidal_periods.loc[index, 'Peak'] = net_ukc_period.max()
        tidal_periods.loc[index, 'Through'] = net_ukc_period.min()
    return tidal_periods


def calculate_accessibility(vessel, trip_index=0, duration=pd.Timedelta(days=5), waterway = 'Waterway'):
    trip_id = vessel.trips.loc[trip_index,'trip_id']
    if trip_id not in vessel.tidal_window_calculations:
        return None
    if vessel.tidal_window_calculation_duration is not None:
        duration = vessel.tidal_window_calculation_duration

    # tidal calculation results
    tidal_window_calculation = vessel.tidal_window_calculations[trip_id]
    if tidal_window_calculation is None:
        results = pd.Series(
            {
                'number_of_tidal_windows': 0.,
                'shortest_tidal_window_id': pd.NA,
                'shortest_tidal_window_duration (s)': pd.Timedelta(seconds=0.),
                'longest_tidal_window_id': pd.NA,
                'longest_tidal_window_duration (s)': pd.Timedelta(seconds=0.),
                'mean_tidal_window_duration (s)': pd.Timedelta(seconds=0.),
                'accessibility_percentage (time %)': 0.,
                'accessibility_percentage (tide %)': 0.,
                'causes_tidal_window (cause %)': {},
                'mean_idle_duration (s)': duration,
                'maximum_idle_duration (s)': duration,
            }
        )
        return results

    tidal_accessibilities_df = tidal_window_calculation['tidal_accessibility'][waterway] 

    # set end time
    start_time = tidal_accessibilities_df.index[0]
    end_time = start_time + duration

    # reset index
    df = tidal_accessibilities_df.copy()
    df.index.name = "Time_start"
    df = df.reset_index()
    df["Time_start"] = pd.to_datetime(df["Time_start"])

    # only considering duration
    df = df[df["Time_start"] <= end_time]

    # add window end time and window_id
    df['Time_end'] = df['Time_start'].shift(-1)
    df.loc[df.index[-1], 'Time_end'] = end_time

    # determine windows
    df['Change'] = df['Accessibility'].ne(df['Accessibility'].shift())
    df['Window_id'] = df['Change'].cumsum()

    window_summary = df.groupby('Window_id').agg(
        Time_start=('Time_start', 'min'),
        Time_end=('Time_end', 'max'),
        Accessibility=('Accessibility', 'first'),
        Condition=('Condition', lambda x: x.value_counts(normalize=True).to_dict())
    ).reset_index()

    # add duration
    window_summary['Duration'] = window_summary['Time_end'] - window_summary['Time_start']

    # calculate duration
    window_summary['Duration'] = window_summary['Duration'].dt.total_seconds()
    windows_summary_accessible = window_summary[window_summary['Accessibility'] == 'Accessible']

    # Calculate idle periods between accessible windows
    df = windows_summary_accessible.sort_values('Time_start').copy()

    # Idle period before first, between, and after accessible windows
    idle_durations = pd.concat([
        # Before first accessible window
        pd.Series([
            (df['Time_start'].iloc[0] - start_time).total_seconds()
        ]),

        # Between accessible windows
        (df['Time_start'] - df['Time_end'].shift(1)).dt.total_seconds().iloc[1:],

        # After last accessible window
        pd.Series([
            (end_time - df['Time_end'].iloc[-1]).total_seconds()
        ])
    ], ignore_index=True)

    # Remove zero or negative idle periods
    idle_durations = idle_durations[idle_durations > 0]

    mean_idle_duration = (
        idle_durations.mean() if not idle_durations.empty else 0
    )

    maximum_idle_duration = (
        idle_durations.max() if not idle_durations.empty else 0
    )

    # determine shortest, longest, and average window
    df = windows_summary_accessible.copy()
    if df.empty:
        return None
    shortest_window_id = df.loc[df['Duration'].idxmin(), 'Window_id']
    shortest_window_duration = df['Duration'].min()
    longest_window_id = df.loc[df['Duration'].idxmax(), 'Window_id']
    longest_window_duration = df['Duration'].max()
    mean_window_duration = df['Duration'].mean()

    # determine accessibility percentage
    total_seconds = duration.total_seconds()
    accessible_seconds = df.loc[df['Accessibility'] == 'Accessible', 'Duration'].sum()
    accessibility_percentage_time = (accessible_seconds / total_seconds) * 100

    # determine accessibility per tide
    tidal_periods = calculate_ukc_per_tidal_period(vessel, trip_index, duration)
    tidal_periods = tidal_periods[tidal_periods.Time_start <= end_time]
    tidal_periods["key"] = 1
    df["key"] = 1
    merged = tidal_periods.merge(df, on="key", suffixes=("_window", "_tide")).drop("key", axis=1)

    # Overlap condition
    overlap = (
        (merged["Time_start_window"] < merged["Time_end_tide"]) &
        (merged["Time_end_window"] > merged["Time_start_tide"])
    )
    overlapping_windows = (
        merged[overlap]
        .sort_values("Duration_window", ascending=False)
        .drop_duplicates(
            subset=["Time_start_window", "Time_end_window"],
            keep="first"
        )
        .copy()
    )

    accessibility_percentage_tide = (
        len(overlapping_windows) / len(tidal_periods) * 100
    )

    # determine normative conditions
    condition_totals = {}
    for _, row in df.iterrows():
        duration_sec = row['Duration']
        for cond, pct in row['Condition'].items():
            condition_totals[cond] = condition_totals.get(cond, 0) + duration_sec * (pct / 100)

    total_seconds = sum(condition_totals.values())
    condition_percent_total = {k: v / total_seconds * 100 for k, v in condition_totals.items()}

    # store results of analysis
    results = pd.Series({
        'number_of_tidal_windows': len(df),
        'shortest_tidal_window_id': shortest_window_id,
        'shortest_tidal_window_duration (s)': pd.Timedelta(seconds=shortest_window_duration),
        'longest_tidal_window_id': longest_window_id,
        'longest_tidal_window_duration (s)': pd.Timedelta(seconds=longest_window_duration),
        'mean_tidal_window_duration (s)': pd.Timedelta(seconds=mean_window_duration),
        'accessibility_percentage (time %)': accessibility_percentage_time,
        'accessibility_percentage (tide %)': accessibility_percentage_tide,
        'causes_tidal_window (cause %)': condition_percent_total,
        'mean_idle_duration (s)': pd.Timedelta(seconds=mean_idle_duration)
            if not np.isnan(mean_idle_duration) else pd.NaT,
        'maximum_idle_duration (s)': pd.Timedelta(seconds=maximum_idle_duration)
            if not np.isnan(maximum_idle_duration) else pd.NaT,
    })

    return results


def calculate_waiting_durations(df):
    """
    Calculate total waiting duration per waiting cause.

    Returns a pandas Series indexed by waiting_type,
    containing Timedelta values.
    """

    waiting_message = r"Waiting for (.*?) (start|stop)"

    waiting_df = df.loc[
        df["Message"].str.contains("Waiting", case=False, na=False)
    ].copy()

    if waiting_df.empty:
        return pd.Series(dtype="timedelta64[ns]")

    waiting_df[["waiting_type", "event"]] = (
        waiting_df["Message"].str.extract(waiting_message)
    )

    waiting_df = waiting_df.dropna(subset=["waiting_type", "event"])
    waiting_df = waiting_df.sort_values("Timestamp")

    # Pair starts and stops for each waiting cause
    active_waits = {}
    durations = {}

    for _, row in waiting_df.iterrows():
        cause = row["waiting_type"]
        event = row["event"]
        timestamp = row["Timestamp"]

        if event == "start":
            active_waits.setdefault(cause, []).append(timestamp)

        elif event == "stop" and active_waits.get(cause):
            start = active_waits[cause].pop(0)
            duration = timestamp - start

            durations[cause] = (
                durations.get(cause, pd.Timedelta(0)) + duration
            )

    return pd.Series(durations, dtype="timedelta64[ns]")


def calculate_port_performance(port, time_start=None, time_stop=None):

    # 1. Initialise performance indicators
    total_vessels_handled = 0

    total_waiting_time = pd.Timedelta(hours=0)
    shortest_service_time = pd.Timedelta('NaT')
    longest_service_time = pd.Timedelta('NaT')
    total_service_time = pd.Timedelta(hours=0)

    vessel_id_shortest_service_time = ""
    vessel_id_longest_service_time = ""

    weighted_vessel_length = 0
    terminal_occupancy = 0

    waiting_time_causes = {}

    # Cargo volumes
    total_imports = 0.0
    total_exports = 0.0
    total_throughput_weighted_waiting = 0.0
    weighted_waiting_causes_numerator = {}

    # 2. Retrieve terminals
    terminals = port.terminals.values()

    for terminal in terminals:

        terminal_performance_df = terminal.get_terminal_performance(
            time_start=time_start,
            time_stop=time_stop
        )

        if terminal_performance_df.empty:
            continue

        vessels_handled_by_terminal = (
            terminal_performance_df["Total vessels handled"]
        )

        total_vessels_handled += vessels_handled_by_terminal

        weighted_vessel_length += (
            vessels_handled_by_terminal *
            terminal_performance_df["Average vessel length"]
        )

        total_throughput_weighted_waiting += (
            terminal_performance_df["Throughput-weighted waiting time"].total_seconds()
            * terminal_performance_df["Total cargo throughput (tonnes)"]
        )

        terminal_throughput = terminal_performance_df[
            "Total cargo throughput (tonnes)"
        ]

        terminal_weighted_waiting = terminal_performance_df[
            "Throughput-weighted waiting time"
        ]

        for cause, percentage in (
            terminal_performance_df[
                "Throughput-weighted waiting time causes"
            ].items()
        ):

            weighted_waiting_causes_numerator[cause] = (
                weighted_waiting_causes_numerator.get(cause, 0.0)
                + (
                    percentage / 100
                    * terminal_weighted_waiting.total_seconds()
                    * terminal_throughput
                )
            )

        # Shortest service time
        if (
            pd.notna(terminal_performance_df["Shortest service time"])
            and (
                pd.isna(shortest_service_time)
                or terminal_performance_df["Shortest service time"]
                < shortest_service_time
            )
        ):

            shortest_service_time = (
                terminal_performance_df["Shortest service time"]
            )

            vessel_id_shortest_service_time = (
                terminal_performance_df["Vessel_id shortest service time"]
            )

        # Longest service time
        if (
            pd.notna(terminal_performance_df["Longest service time"])
            and (
                pd.isna(longest_service_time)
                or terminal_performance_df["Longest service time"]
                > longest_service_time
            )
        ):

            longest_service_time = (
                terminal_performance_df["Longest service time"]
            )

            vessel_id_longest_service_time = (
                terminal_performance_df["Vessel_id longest service time"]
            )

        # Aggregate waiting and service times
        waiting_time_for_terminal = (
            terminal_performance_df["Total waiting time"]
        )

        total_service_time += (
            terminal_performance_df["Total service time"]
        )

        total_waiting_time += waiting_time_for_terminal

        # Aggregate terminal occupancy
        terminal_occupancy += (
            terminal_performance_df["Terminal occupancy (%)"]
        )

        # Aggregate waiting-time causes
        for cause, proportion in (
            terminal_performance_df["Causes waiting time"].items()
        ):

            if cause not in waiting_time_causes:
                waiting_time_causes[cause] = pd.Timedelta(0)

            waiting_time_causes[cause] += (
                proportion * waiting_time_for_terminal / 100
            )

        # Aggregate cargo volumes
        total_imports += (
            terminal_performance_df["Total imports (tonnes)"]
        )

        total_exports += (
            terminal_performance_df["Total exports (tonnes)"]
        )

    # 3. Calculate averages
    if total_vessels_handled > 0:

        average_service_time = (
            total_service_time / total_vessels_handled
        )

        average_waiting_time = (
            total_waiting_time / total_vessels_handled
        )

        average_vessel_length = (
            weighted_vessel_length / total_vessels_handled
        )

        waiting_time_rate = (
            average_waiting_time / average_service_time
            if average_service_time > pd.Timedelta(0)
            else float("nan")
        )

    else:

        average_service_time = pd.NaT
        average_waiting_time = pd.NaT
        average_vessel_length = float("nan")
        waiting_time_rate = float("nan")

    # 4. Average terminal occupancy
    terminal_occupancy = (
        terminal_occupancy / len(terminals)
        if len(terminals) > 0
        else float("nan")
    )

    # 5. Calculate waiting-time cause proportions
    if total_waiting_time > pd.Timedelta(0):

        waiting_time_causes = {
            cause: waiting_time / total_waiting_time * 100
            for cause, waiting_time in waiting_time_causes.items()
        }

    total_cargo_throughput = total_imports + total_exports

    throughput_weighted_waiting_time = pd.Timedelta(seconds = (
        total_throughput_weighted_waiting / total_cargo_throughput
        if total_cargo_throughput > 0
        else float("nan")
    ))

    total_weighted_waiting_numerator = (
        total_throughput_weighted_waiting
    )

    throughput_weighted_waiting_causes = {
        cause: (
            numerator / total_weighted_waiting_numerator * 100
            if total_weighted_waiting_numerator > 0
            else 0.0
        )
        for cause, numerator in weighted_waiting_causes_numerator.items()
    }

    # 6. Compile results
    performance = pd.Series({

        "Total vessels handled": total_vessels_handled,
        "Average vessel length": average_vessel_length,

        "Shortest service time": shortest_service_time,
        "Vessel_id shortest service time": vessel_id_shortest_service_time,

        "Average service time": average_service_time,

        "Longest service time": longest_service_time,
        "Vessel_id longest service time": vessel_id_longest_service_time,

        "Total service time": total_service_time,

        "Terminal occupancy (%)": terminal_occupancy,

        "Average waiting time": average_waiting_time,
        "Total waiting time": total_waiting_time,
        "Waiting time rate": waiting_time_rate,

        "Causes waiting time": waiting_time_causes,

        "Total imports (tonnes)": total_imports,
        "Total exports (tonnes)": total_exports,
        "Total cargo throughput (tonnes)": total_cargo_throughput, 
        "Throughput-weighted waiting time": throughput_weighted_waiting_time,
        "Throughput-weighted waiting time causes": throughput_weighted_waiting_causes,
    })

    return performance


def calculate_terminal_performance(terminal, time_start=None, time_stop=None):

    # 1. Initialise performance indicators
    total_vessels_handled = 0

    total_waiting_time = pd.Timedelta(hours=0)
    shortest_service_time = pd.Timedelta('NaT')
    longest_service_time = pd.Timedelta('NaT')
    total_service_time = pd.Timedelta(hours=0)

    vessel_id_shortest_service_time = ""
    vessel_id_longest_service_time = ""

    weighted_vessel_length = 0
    terminal_occupancy = 0

    waiting_time_causes = {}

    # Cargo volumes
    total_imports = 0.0
    total_exports = 0.0
    total_throughput_weighted_waiting = 0.0
    weighted_waiting_causes_numerator = {}

    # 2. Retrieve berths
    berths = terminal.berths.items

    for berth in berths:

        berth_performance_df = berth.get_berth_performance(
            time_start=time_start,
            time_stop=time_stop
        )

        if berth_performance_df.empty:
            continue

        vessels_handled_by_berth = (
            berth_performance_df["Total vessels handled"]
        )

        total_vessels_handled += vessels_handled_by_berth

        weighted_vessel_length += (
            vessels_handled_by_berth *
            berth_performance_df["Average vessel length"]
        )

        total_throughput_weighted_waiting += (
            berth_performance_df["Throughput-weighted waiting time"].total_seconds()
            * berth_performance_df["Total cargo throughput (tonnes)"]
        )

        berth_throughput = berth_performance_df[
            "Total cargo throughput (tonnes)"
        ]

        berth_weighted_waiting = berth_performance_df[
            "Throughput-weighted waiting time"
        ]

        for cause, percentage in (
            berth_performance_df[
                "Throughput-weighted waiting time causes"
            ].items()
        ):

            weighted_waiting_causes_numerator[cause] = (
                weighted_waiting_causes_numerator.get(cause, 0.0)
                + (
                    percentage / 100
                    * berth_weighted_waiting.total_seconds()
                    * berth_throughput
                )
            )

        # Shortest service time
        if (
            pd.notna(berth_performance_df["Shortest service time"])
            and (
                pd.isna(shortest_service_time)
                or berth_performance_df["Shortest service time"]
                < shortest_service_time
            )
        ):

            shortest_service_time = (
                berth_performance_df["Shortest service time"]
            )

            vessel_id_shortest_service_time = (
                berth_performance_df["Vessel_id shortest service time"]
            )

        # Longest service time
        if (
            pd.notna(berth_performance_df["Longest service time"])
            and (
                pd.isna(longest_service_time)
                or berth_performance_df["Longest service time"]
                > longest_service_time
            )
        ):

            longest_service_time = (
                berth_performance_df["Longest service time"]
            )

            vessel_id_longest_service_time = (
                berth_performance_df["Vessel_id longest service time"]
            )

        # Aggregate waiting and service times
        waiting_time_for_berth = (
            berth_performance_df["Total waiting time"]
        )

        total_service_time += (
            berth_performance_df["Total service time"]
        )

        total_waiting_time += waiting_time_for_berth

        # Aggregate berth occupancy
        terminal_occupancy += (
            berth_performance_df["Berth occupancy (%)"]
        )

        # Aggregate waiting-time causes
        for cause, proportion in (
            berth_performance_df["Causes waiting time"].items()
        ):

            if cause not in waiting_time_causes:
                waiting_time_causes[cause] = pd.Timedelta(0)

            waiting_time_causes[cause] += (
                proportion * waiting_time_for_berth / 100
            )

        # Aggregate cargo volumes
        total_imports += (
            berth_performance_df["Total imports (tonnes)"]
        )

        total_exports += (
            berth_performance_df["Total exports (tonnes)"]
        )

    # 3. Calculate averages
    if total_vessels_handled > 0:

        average_service_time = (
            total_service_time / total_vessels_handled
        )

        average_waiting_time = (
            total_waiting_time / total_vessels_handled
        )

        average_vessel_length = (
            weighted_vessel_length / total_vessels_handled
        )

        waiting_time_rate = (
            average_waiting_time / average_service_time
            if average_service_time > pd.Timedelta(0)
            else float("nan")
        )

    else:

        average_service_time = pd.NaT
        average_waiting_time = pd.NaT
        average_vessel_length = float("nan")
        waiting_time_rate = float("nan")

    # 4. Average terminal occupancy
    terminal_occupancy = (
        terminal_occupancy / len(berths)
        if len(berths) > 0
        else float("nan")
    )

    # 5. Calculate waiting-time cause proportions
    if total_waiting_time > pd.Timedelta(0):

        waiting_time_causes = {
            cause: waiting_time / total_waiting_time * 100
            for cause, waiting_time in waiting_time_causes.items()
        }

    total_cargo_throughput = total_imports + total_exports

    throughput_weighted_waiting_time = pd.Timedelta(seconds=(
        total_throughput_weighted_waiting / total_cargo_throughput
        if total_cargo_throughput > 0
        else float("nan")
    ))

    total_weighted_waiting_numerator = (
        total_throughput_weighted_waiting
    )

    throughput_weighted_waiting_causes = {
        cause: (
            numerator / total_weighted_waiting_numerator * 100
            if total_weighted_waiting_numerator > 0
            else 0.0
        )
        for cause, numerator in weighted_waiting_causes_numerator.items()
    }

    # 6. Compile results
    performance = pd.Series({

        "Total vessels handled": total_vessels_handled,
        "Average vessel length": average_vessel_length,

        "Shortest service time": shortest_service_time,
        "Vessel_id shortest service time": vessel_id_shortest_service_time,

        "Average service time": average_service_time,

        "Longest service time": longest_service_time,
        "Vessel_id longest service time": vessel_id_longest_service_time,

        "Total service time": total_service_time,

        "Terminal occupancy (%)": terminal_occupancy,

        "Average waiting time": average_waiting_time,
        "Total waiting time": total_waiting_time,
        "Waiting time rate": waiting_time_rate,

        "Causes waiting time": waiting_time_causes,

        "Total imports (tonnes)": total_imports,
        "Total exports (tonnes)": total_exports,
        "Total cargo throughput (tonnes)": total_cargo_throughput,
        "Throughput-weighted waiting time": throughput_weighted_waiting_time,
        "Throughput-weighted waiting time causes": throughput_weighted_waiting_causes,
    })

    return performance


def add_trip_waiting_times(port):
    """
    Calculate waiting-time statistics for each vessel port call.

    Waiting events are assigned based on:
        - Start: time_arrival_at_port
        - Stop: next time_arrival_at_port of the same vessel
        - Last trip: env.simulation_stop

    Results are stored in port.vessel_trips.
    """

    df = port.vessel_trips.copy()

    # Initialize result columns
    df["total_waiting_time"] = pd.Timedelta(0)
    df["waiting_time_causes"] = [{} for _ in range(len(df))]
    df["waiting_time_percentages"] = [{} for _ in range(len(df))]

    # Convert timestamps
    df["time_arrival_at_port"] = pd.to_datetime(
        df["time_arrival_at_port"]
    )

    # Retrieve vessel objects
    vessel_by_id = dict(
        zip(
            port.env.vessels["id"],
            port.env.vessels["obj"]
        )
    )

    # Process accepted trips only
    accepted = df["status"] == "accepted"

    for vessel_id, group in df[accepted].groupby("vessel_id"):

        vessel = vessel_by_id.get(vessel_id)

        if vessel is None:
            continue

        logbook_df = pd.DataFrame(vessel.logbook)

        if logbook_df.empty:
            continue

        logbook_df["Timestamp"] = pd.to_datetime(
            logbook_df["Timestamp"]
        )

        logbook_df = logbook_df.sort_values("Timestamp")

        # Sort trips by port arrival
        group = group.sort_values("time_arrival_at_port")

        trip_indices = group.index.tolist()
        trip_starts = group["time_arrival_at_port"].tolist()

        for i, trip_index in enumerate(trip_indices):

            trip_start = trip_starts[i]

            # Determine end of port-call period
            if i < len(trip_starts) - 1:
                trip_stop = trip_starts[i + 1]
            else:
                trip_stop = port.env.simulation_stop

            # Select logbook events belonging to this period
            trip_logbook = logbook_df[
                (logbook_df["Timestamp"] >= trip_start) &
                (logbook_df["Timestamp"] < trip_stop)
            ].copy()

            # Calculate waiting durations
            waiting_durations = calculate_waiting_durations(
                trip_logbook
            )

            total_waiting_time = waiting_durations.sum()

            # Calculate percentages
            if total_waiting_time > pd.Timedelta(0):

                waiting_percentages = {
                    cause: round(
                        (duration / total_waiting_time) * 100,
                        1
                    )
                    for cause, duration in waiting_durations.items()
                }

            else:
                waiting_percentages = {}

            # Store results
            df.at[trip_index, "total_waiting_time"] = (
                total_waiting_time
            )

            df.at[trip_index, "waiting_time_causes"] = (
                waiting_durations.to_dict()
            )

            df.at[trip_index, "waiting_time_percentages"] = (
                waiting_percentages
            )

    port.vessel_trips = df

    return port.vessel_trips


def add_trip_cargo_volumes(
    port,
    cb=0.85,
    water_density=1.025
):
    df = port.vessel_trips.copy()

    # 1. Initialise cargo columns
    df["imports_tonnes"] = 0.0
    df["exports_tonnes"] = 0.0

    # 2. Process accepted trips only
    accepted = df["status"] == "accepted"

    df["time_arrival_at_port"] = pd.to_datetime(
        df["time_arrival_at_port"]
    )

    # 3. Identify inbound and outbound movements
    df["movement_type"] = np.where(
        df["berth"].notna(),
        "inbound",
        "outbound"
    )

    # 4. Calculate vessel displacement
    df["displacement_tonnes"] = (
        df["vessel_L"]
        * df["vessel_B"]
        * df["vessel_T"]
        * cb
        * water_density
    )

    # 5. Sort accepted trips chronologically
    accepted_df = df.loc[accepted].sort_values(
        by=["vessel_id", "time_arrival_at_port"]
    )

    # 6. Pair inbound and outbound movements
    for vessel_id, group in accepted_df.groupby("vessel_id"):

        inbound = group[
            group["movement_type"] == "inbound"
        ]

        outbound = group[
            group["movement_type"] == "outbound"
        ]

        if inbound.empty or outbound.empty:
            continue

        for (in_idx, arrival), (out_idx, departure) in zip(
            inbound.iterrows(),
            outbound.iterrows()
        ):

            # Calculate displacement difference
            difference = (
                departure["displacement_tonnes"]
                - arrival["displacement_tonnes"]
            )

            # Determine cargo flows
            imports = max(-difference, 0)
            exports = max(difference, 0)

            # 7. Store BOTH cargo flows on inbound trip
            if not difference: #TODO: what to do when there is no change in draught between the trips?
                imports = departure["displacement_tonnes"]/2
                exports = arrival["displacement_tonnes"]/2
                
            df.at[in_idx, "imports_tonnes"] = imports
            df.at[in_idx, "exports_tonnes"] = exports


    # 8. Calculate total cargo throughput per trip
    df["total_cargo_tonnes"] = (
        df["imports_tonnes"]
        + df["exports_tonnes"]
    )

    # 9. Update original port DataFrame
    port.vessel_trips = df

    return port.vessel_trips


def calculate_berth_performance(berth, time_start=None, time_stop=None):
    from opentnsim.port.mixins.berth import IsJetty, IsQuay

    # 1. Define and validate simulation period
    if time_start is None:
        time_start = berth.env.simulation_start

    if time_stop is None:
        time_stop = berth.env.simulation_stop

    if time_start > time_stop:
        raise ValueError("time_start must be before time_stop!")

    if time_start < berth.env.simulation_start:
        raise ValueError("time_start is before simulation_start!")

    if time_stop > berth.env.simulation_stop:
        raise ValueError("time_stop is after simulation_stop!")

    simulation_duration = time_stop - time_start

    if simulation_duration <= pd.Timedelta(0):
        raise ValueError("Simulation duration must be positive!")

    port = berth.terminal.port

    # 2. Ensure trip waiting-time information is available
    required_waiting_columns = [
        "total_waiting_time",
        "waiting_time_causes",
        "waiting_time_percentages"
    ]

    if not all(
        column in port.vessel_trips.columns
        for column in required_waiting_columns
    ):
        add_trip_waiting_times(port)

    # 3. Ensure trip cargo-volume information is available
    required_cargo_columns = [
        "imports_tonnes",
        "exports_tonnes"
    ]

    if not all(
        column in port.vessel_trips.columns
        for column in required_cargo_columns
    ):
        add_trip_cargo_volumes(port)

    trips_df = (
        port.vessel_trips
        .drop_duplicates(subset="trip_id")
        .set_index("trip_id")
    )

    # 4. Retrieve berth occupation data
    occupied_df = berth.berth_occupation.copy()

    occupied_df["time_start"] = pd.to_datetime(
        occupied_df["time_start"]
    )

    occupied_df["time_stop"] = pd.to_datetime(
        occupied_df["time_stop"]
    )

    occupied_df = occupied_df.sort_values("time_start")

    # Select occupations overlapping with analysis period
    occupied_df = occupied_df[
        (occupied_df.time_start < time_stop) &
        (occupied_df.time_stop > time_start)
    ].copy()

    if occupied_df.empty:
        return pd.Series()

    # 5. Clip occupation durations to analysis period
    occupied_df["duration"] = (
        occupied_df["time_stop"].clip(upper=time_stop) -
        occupied_df["time_start"].clip(lower=time_start)
    )

    occupied_df["duration_s"] = (
        occupied_df["duration"].dt.total_seconds()
    )

    # Select only trips that occupied this berth
    berth_trip_ids = occupied_df["trip_id"].dropna().unique()

    berth_trips_df = trips_df.loc[
        trips_df.index.isin(berth_trip_ids)
    ].copy()

    # Calculate throughput-weighted waiting time for this berth
    total_throughput_weighted_waiting = (
        berth_trips_df["total_waiting_time"].dt.total_seconds()
        * berth_trips_df["total_cargo_tonnes"]
    ).sum()

    total_throughput = berth_trips_df["total_cargo_tonnes"].sum()

    throughput_weighted_waiting_time = pd.Timedelta(
        seconds=(
            total_throughput_weighted_waiting / total_throughput
            if total_throughput > 0
            else 0
        )
    )

    # Calculate throughput-weighted waiting time per cause
    weighted_waiting_causes = {}

    all_causes = set(
        cause
        for causes in berth_trips_df["waiting_time_causes"]
        for cause in causes
    )

    for cause in all_causes:

        weighted_waiting_causes[cause] = (
            sum(
                causes.get(cause, pd.Timedelta(0)).total_seconds()
                * throughput
                for causes, throughput in zip(
                    berth_trips_df["waiting_time_causes"],
                    berth_trips_df["total_cargo_tonnes"]
                )
            ) / total_throughput
            if total_throughput > 0
            else 0
        )

        weighted_waiting_causes[cause] = pd.Timedelta(
            seconds=weighted_waiting_causes[cause]
        )/throughput_weighted_waiting_time*100

    total_vessels_handled = len(occupied_df)

    shortest_occupation = pd.Timedelta(
        seconds=occupied_df.duration_s.min()
    )

    shortest_occupation_index = occupied_df.duration_s.idxmin()

    shortest_occupation_id = occupied_df.loc[
        shortest_occupation_index, "vessel_id"
    ]

    mean_occupation = pd.Timedelta(
        seconds=occupied_df.duration_s.mean()
    )

    longest_occupation = pd.Timedelta(
        seconds=occupied_df.duration_s.max()
    )

    longest_occupation_index = occupied_df.duration_s.idxmax()

    longest_occupation_id = occupied_df.loc[
        longest_occupation_index, "vessel_id"
    ]

    total_occupied_duration = pd.Timedelta(
        seconds=occupied_df.duration_s.sum()
    )

    # 6. Retrieve vessel objects
    vessel_by_id = dict(
        zip(
            berth.env.vessels["id"],
            berth.env.vessels["obj"]
        )
    )

    vessels_at_berth = {}

    for vessel_id in occupied_df.vessel_id.unique():

        vessel = vessel_by_id.get(vessel_id)

        if vessel is not None:
            vessels_at_berth[vessel.id] = vessel

    # 7. Calculate waiting times and cargo volumes per trip
    berth_waiting_time_causes = {}

    total_waiting_time_at_berth = pd.Timedelta(0)

    total_imports = 0.0
    total_exports = 0.0

    for _, occupation in occupied_df.iterrows():

        trip_id = occupation.trip_id

        if trip_id not in trips_df.index:
            continue

        trip = trips_df.loc[trip_id]

        # Waiting times
        total_waiting_time_at_berth += (
            trip["total_waiting_time"]
        )

        waiting_durations = trip["waiting_time_causes"]

        for waiting_cause, waiting_duration in waiting_durations.items():

            berth_waiting_time_causes[waiting_cause] = (
                berth_waiting_time_causes.get(
                    waiting_cause, pd.Timedelta(0)
                ) + waiting_duration
            )

        # Cargo volumes
        total_imports += trip["imports_tonnes"]
        total_exports += trip["exports_tonnes"]

    total_cargo_throughput = total_imports + total_exports

    # 8. Calculate average vessel characteristics
    if vessels_at_berth:

        average_vessel_length = np.mean(
            [vessel.L for vessel in vessels_at_berth.values()]
        )

    else:
        average_vessel_length = np.nan

    average_waiting_time = (
        total_waiting_time_at_berth / total_vessels_handled
    )

    # 9. Calculate waiting-time cause percentages
    if total_waiting_time_at_berth > pd.Timedelta(0):

        waiting_cause_reasons = {
            waiting_cause: np.round(
                (waiting_time / total_waiting_time_at_berth) * 100,
                1
            )
            for waiting_cause, waiting_time
            in berth_waiting_time_causes.items()
        }

    else:
        waiting_cause_reasons = {}

    # 10. Calculate berth occupancy
    if not vessels_at_berth:

        berth_occupancy = 0.

    elif isinstance(berth, IsQuay):

        number_of_berths = (
            berth.berth_length / average_vessel_length
        )

        berth_occupancy = (
            total_occupied_duration /
            (number_of_berths * simulation_duration)
        ) * 100

    elif isinstance(berth, IsJetty):

        berth_occupancy = (
            total_occupied_duration / simulation_duration
        ) * 100

    else:
        berth_occupancy = np.nan

    # 11. Calculate waiting-time rate
    waiting_time_rate = (
        total_waiting_time_at_berth / total_occupied_duration
        if total_occupied_duration > pd.Timedelta(0)
        else np.nan
    )

    # 12. Compile results
    results = pd.Series({
        "Total vessels handled": total_vessels_handled,
        "Average vessel length": average_vessel_length,
        "Shortest service time": shortest_occupation,
        "Vessel_id shortest service time": shortest_occupation_id,
        "Average service time": mean_occupation,
        "Longest service time": longest_occupation,
        "Vessel_id longest service time": longest_occupation_id,
        "Total service time": total_occupied_duration,
        "Berth occupancy (%)": berth_occupancy,
        "Average waiting time": average_waiting_time,
        "Total waiting time": total_waiting_time_at_berth,
        "Waiting time rate": waiting_time_rate,
        "Causes waiting time": waiting_cause_reasons,
        "Total imports (tonnes)": total_imports,
        "Total exports (tonnes)": total_exports,
        "Total cargo throughput (tonnes)": total_cargo_throughput,
        "Throughput-weighted waiting time": throughput_weighted_waiting_time,
        "Throughput-weighted waiting time causes": weighted_waiting_causes,
    })

    return results


def calculate_estimated_arrival_and_departure_times_at_port_and_berth(vessel, origin, berth, delay = pd.Timedelta(seconds = 0)):
    sailing_time_to_port = berth.terminal.port.determine_sailing_time_to_port(vessel, origin, berth)
    current_time = pd.Timestamp(datetime.datetime.fromtimestamp(vessel.env.now))
    eta_port = current_time + sailing_time_to_port
    sailing_time_to_berth = calculate_sailing_time_to_berth(vessel, origin, berth)
    eta_berth = current_time + sailing_time_to_berth + delay
    time_at_berth = vessel.berthing_time*60 + vessel.loading_time*3600 + vessel.deberthing_time*60
    etd_berth = eta_berth + pd.Timedelta(seconds=time_at_berth)
    eta_port, eta_berth, etd_berth = eta_port.round('s'), eta_berth.round('s'), etd_berth.round('s')
    return eta_port, eta_berth, etd_berth


def calculate_sailing_time_to_berth(vessel, origin, berth):
    destination = berth.node
    route = get_shortest_route(vessel.env.graph, origin, destination, vessel)
    edge_route = node_path_to_edge_path(vessel.env.graph, route)
    sailing_time, _ = get_sailing_time(vessel, edge_route)
    sailing_time = pd.Timedelta(seconds=sailing_time)
    return sailing_time


def calculate_availability_quay_positions(quay, time_start = None):
    if time_start is None:
        time_start = pd.Timestamp(datetime.datetime.fromtimestamp(quay.env.now))

    df = quay.berth_occupation.copy()

    df["time_start"] = pd.to_datetime(df["time_start"])
    df["time_stop"] = pd.to_datetime(df["time_stop"])

    time_start = pd.Timestamp(time_start)
    simulation_stop = pd.Timestamp(quay.env.simulation_stop)
    quay_length = 500.

    # Keep operations overlapping the requested time window
    df = df[
        (df["time_start"] < simulation_stop)
        & (df["time_stop"] > time_start)
    ].copy()

    df["time_start"] = df["time_start"].clip(lower=time_start)
    df["time_stop"] = df["time_stop"].clip(upper=simulation_stop)

    times = sorted(
        {time_start, simulation_stop}
        | set(df["time_start"])
        | set(df["time_stop"])
    )

    # Fixed spatial segments
    positions = sorted(
        {0., quay_length}
        | set(df["position_start"])
        | set(df["position_stop"])
    )
    positions = [p for p in positions if 0 <= p <= quay_length]
    segments = list(zip(positions[:-1], positions[1:]))

    rows = []

    for start, stop in zip(times[:-1], times[1:]):
        active = df[
            (df["time_start"] < stop)
            & (df["time_stop"] > start)
        ]

        occupied = sorted(
            (
                max(0, min(r.position_start, r.position_stop)),
                min(quay_length, max(r.position_start, r.position_stop)),
            )
            for r in active.itertuples()
        )

        # Merge overlapping occupied sections
        merged = []
        for left, right in occupied:
            if left >= right:
                continue
            if merged and left <= merged[-1][1]:
                merged[-1] = (
                    merged[-1][0],
                    max(merged[-1][1], right),
                )
            else:
                merged.append((left, right))

        # Calculate available quay sections
        cursor = 0
        free = []

        for left, right in merged:
            if cursor < left:
                free.append((cursor, left))
            cursor = max(cursor, right)

        if cursor < quay_length:
            free.append((cursor, quay_length))

        for pos_start, pos_stop in free:
            rows.append({
                "time_start": start,
                "time_stop": stop,
                "position_start": pos_start,
                "position_stop": pos_stop,
            })

    availability = pd.DataFrame(rows)

    columns = [
        "position_start", "position_stop",
        "time_start", "time_stop",
    ]

    if availability.empty:
        return pd.DataFrame(columns=columns)

    # Merge continuous availability for each fixed position segment
    result = []

    for pos_start, pos_stop in segments:
        available = availability[
            (availability["position_start"] <= pos_start)
            & (availability["position_stop"] >= pos_stop)
        ].sort_values("time_start")

        current_start = None
        current_stop = None

        for row in available.itertuples():
            start, stop = row.time_start, row.time_stop

            if current_start is None:
                current_start, current_stop = start, stop
            elif start <= current_stop:
                current_stop = max(current_stop, stop)
            else:
                result.append({
                    "position_start": pos_start,
                    "position_stop": pos_stop,
                    "time_start": current_start,
                    "time_stop": current_stop,
                })
                current_start, current_stop = start, stop

        if current_start is not None:
            result.append({
                "position_start": pos_start,
                "position_stop": pos_stop,
                "time_start": current_start,
                "time_stop": current_stop,
            })

    quay_length_availability = pd.DataFrame(result, columns=columns).sort_values(["position_start", "time_start"]).reset_index(drop=True)
    quay_length_availability['length_available'] = quay_length_availability['position_stop'] - quay_length_availability['position_start']
    quay_length_availability = quay_length_availability[(quay_length_availability.time_start == time_start)].copy()
    return quay_length_availability