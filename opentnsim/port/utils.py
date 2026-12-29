import copy
import datetime
import pandas as pd
import geopandas as gpd
import numpy as np
import networkx as nx
import shapely
import shapely.geometry
import shapely.ops
import inspect
import textwrap
import inspect
import re
import ast
import heapq
from collections import defaultdict
from opentnsim.graph.utils import get_sailing_time, get_trajectory, node_path_to_edge_path, get_shortest_route
from opentnsim.graph.calculations import transform_geometry
from opentnsim.environment.mixins.hydrodynamics import HydrodynamicDataManager
from opentnsim.port.mixins.rules import RuleEngine, TrafficRules, RuleParser, function_namespace

# Switch off the SettingWithCopyWarning of pandas 2 for the dataframes in this module. This only works for pandas 2: pandas 3
# no longer has this warning (it uses copy-on-write) and warns about setting this option.
PANDAS_MAJOR_VERSION = int(pd.__version__.split(".")[0])
if PANDAS_MAJOR_VERSION < 3:
    pd.options.mode.chained_assignment = None


def get_vessel_from_id(env, vessel_ids):
    vessels = []
    vessel_by_id = dict(zip(env.vessels["id"], env.vessels["obj"]))
    for vessel_id in vessel_ids:
        vessel = vessel_by_id.get(vessel_id, None)
        if vessel is None:
            continue
        vessels.append(vessel)
    return vessels


def create_logbook_with_directed_distances(vessel, route, epsg_out='EPSG:4087'):
    first_index = 0
    df = pd.DataFrame(vessel.logbook)
    corrected_df = pd.DataFrame()
    for _, route_sailed in enumerate(vessel.routes_sailed):
        selected_route = [node for node in route_sailed if node in route]
        if not selected_route:
            continue
        route_geometry, _ = get_trajectory(vessel.env.graph,route[0],route[-1])
        route_geometry_m = transform_geometry(route_geometry, epsg_out = epsg_out)
        mask = df.index > first_index
        # The lambda gets the pattern as default argument, so that it keeps the value of this pass of the loop (a lambda
        # that uses the variable directly looks it up when it is called, and would see the value of a later pass).
        pattern = rf'\b{selected_route[-1]}\b'
        mask2 = df[mask].Message.apply(lambda x, pattern=pattern: bool(re.search(pattern, x)) and 'stop' in x)
        last_index_df = df[mask][mask2]
        if last_index_df.empty:
            continue
        last_index = last_index_df.iloc[0].name
        df_route = df[(df.index >= first_index) & (df.index <= last_index)]
        
        gdf_route = gpd.GeoDataFrame(df_route,geometry='Geometry',crs="EPSG:4326")
        gdf_route = gdf_route.to_crs(epsg_out)
        df_route['Value'] = gdf_route['Geometry'].apply(route_geometry_m.project)
        first_index = last_index + 1
        corrected_df = pd.concat([corrected_df, df_route])
    corrected_df = corrected_df.ffill()
    return corrected_df


def check_if_vessel_is_tide_bound(df_tidal_availability):
    tide_bound = False
    if False in df_tidal_availability.values:
        tide_bound = True
    return tide_bound


def determine_nearest_anchorage_area(vessel, node, port, route = None):
    if route is None:
        route = vessel.route

    # Loop over the nodes of the network and identify all the anchorage areas:
    available_anchorages = []
    for anchorage in port.anchorage_areas.values():
        node_anchorage = anchorage.node
        # Determine if the anchorage area can be reached
        try:
            route_to_anchorage = get_shortest_route(vessel.env.graph, node, node_anchorage, vessel)
            route_from_anchorage = get_shortest_route(vessel.env.graph, node_anchorage, route[-1], vessel)
        except nx.NetworkXException:
            # networkx raises NetworkXNoPath if there is no route and NodeNotFound if the node is not in the graph
            continue

        anchorage_capacity = anchorage.resource.capacity
        anchorage_intensity = len(anchorage.resource.users)
        anchorage_availability = anchorage_capacity - anchorage_intensity
        edge_route_to_anchorage = node_path_to_edge_path(vessel.env.graph, route_to_anchorage)
        edge_route_from_anchorage = node_path_to_edge_path(vessel.env.graph, route_from_anchorage)
        sailing_time_to_anchorage, _ = get_sailing_time(vessel, edge_route_to_anchorage)
        sailing_time_from_anchorage, _ = get_sailing_time(vessel, edge_route_from_anchorage)
        if sailing_time_to_anchorage == float('inf') or sailing_time_from_anchorage == float('inf'):
            continue

        anchorage_info = {
            'anchorage_area': anchorage,
            'sailing_edge_route_to_anchorage': edge_route_to_anchorage,
            'sailing_edge_route_from_anchorage': edge_route_from_anchorage,
            'availability_anchorage': anchorage_availability,
            'sailing_time_to_anchorage': pd.Timedelta(seconds = sailing_time_to_anchorage),
            'sailing_time_from_anchorage': pd.Timedelta(seconds = sailing_time_from_anchorage),

        }

        available_anchorages.append(pd.DataFrame([anchorage_info], index = [node_anchorage]))

    if available_anchorages:
        available_anchorages_df = pd.concat(available_anchorages)
    else:
        raise ValueError(f'There are no available anchorage areas for vessel "{vessel.name}".')
    
    node_anchorage = None
    if not available_anchorages_df.empty:
        available_anchorages_df['total_sailing_time'] = (
            available_anchorages_df['sailing_time_to_anchorage'] + 
            available_anchorages_df['sailing_time_from_anchorage']
        )
        available_anchorages_df = available_anchorages_df.sort_values('total_sailing_time')
        anchorage_info = available_anchorages_df.iloc[0]
        anchorage = anchorage_info.anchorage_area

    return anchorage, anchorage_info


def determine_if_vessel_needs_to_sail_to_the_anchorage_area(vessel, origin, anchorage_area, waiting_time):
    sail_to_anchorage_area = False
    route_to_anchorage_area = get_shortest_route(vessel.env.graph, origin, anchorage_area.node, vessel)
    edge_route_to_anchorage = node_path_to_edge_path(vessel.env.graph, route_to_anchorage_area)
    sailing_time_to_anchorage_area, _ = get_sailing_time(vessel, edge_route_to_anchorage)
    if waiting_time > sailing_time_to_anchorage_area:
        sail_to_anchorage_area = True
    return sail_to_anchorage_area


def get_berth(vessel, berths):
    berth = None
    if not hasattr(vessel,'berth'):
        return berth
    for b in berths:
        if b.name == vessel.berth:
            berth = b
            break
    return berth


def determine_new_route_for_vessel(vessel):
    new_route = None
    origin = vessel.route[-1]
    if vessel.next_destination is not None:
        destination = vessel.next_destination
        new_route = get_shortest_route(vessel.env.graph, origin, destination, vessel)
    elif len(vessel.next_terminals):
        vessel.next_terminals = vessel.next_terminals[1:]
    return new_route


def determine_vessel_waiting_events(
    port,
    port_availability_df,
    delay = 0.,
):
    """
    Determine the waiting events for a vessel.

    The conflict_df is expected to contain conflict information with
    potentially multiple rows per conflict block. Conflict information
    is propagated over the corresponding waiting period.

    Returns
    -------
    waiting_events_dict
    conflict_edges_dict
    conflicts_dict
    vessels_in_conflict_dict
    """

    # 1) Prepare availability dataframe
    df = port_availability_df.copy()

    # Overall availability
    df["Combined"] = df.all(axis=1)

    # Remove consecutive duplicate availability states
    with pd.option_context("future.no_silent_downcasting", True):
        df = df.ffill().bfill()

    df = df[df.ne(df.shift()).any(axis=1)]

    with pd.option_context("future.no_silent_downcasting", True):
        df = df.ffill()

    # 2) Remove True periods shorter than 1 minute
    combined = df["Combined"].astype("boolean")
    groups = combined.ne(combined.shift()).cumsum()
    run_start = df.index.to_series().groupby(groups).transform("first")
    next_run_start = run_start.groupby(groups).transform("first").shift(-1)
    next_run_value = combined.groupby(groups).transform("first").shift(-1)
    remove = (
        combined.eq(True)
        & next_run_value.eq(False)
        & next_run_start.notna()
        & (next_run_start - run_start < pd.Timedelta(minutes=1))
    )
    df = df.loc[~remove]

    # 3) Determine why the vessel is waiting
    def get_waiting_time_reason(row, cols_to_check):
        reasons = []

        for column in cols_to_check:
            if column in row.index and row[column] is not True:
                reasons.append(column)

        if not reasons:
            return ""

        if len(reasons) == 1:
            return reasons[0]

        return ", ".join(reasons[:-1]) + " and " + reasons[-1]

    cols_to_check = [
        col
        for col in port_availability_df.columns
        if col != "Combined"
    ]

    df["Reason"] = df[cols_to_check].apply(
        lambda row: get_waiting_time_reason(row, cols_to_check),
        axis=1,
    )

    # 4) Find first time at which everything becomes available
    current_time = pd.Timestamp(datetime.datetime.fromtimestamp(port.env.now))
    current_time += pd.Timedelta(seconds = delay)
    first_pos = df.index.searchsorted(current_time, side="right") - 1
    df = df.iloc[max(first_pos, 0):]  

    port_available_df = df[df["Combined"] == True]
    waiting_events_dict = {}
    if port_available_df.empty:
        # trip not possible
        waiting_events_dict['Not possible'] = None
        return waiting_events_dict
    
    first_entry_time = port_available_df.iloc[0].name
    waiting_events = df.loc[:first_entry_time]
    waiting_events.index = [current_time, *waiting_events.index[1:]]

    # 5) Calculate duration of every waiting interval
    waiting_times = (
        waiting_events.index.to_series().shift(-1)
        - waiting_events.index
    ).apply(
        lambda x: x.total_seconds()
        if pd.notna(x)
        else None
    )

    # 6) Build dictionaries
    event_number = 0
    for i in range(len(waiting_events) - 1):
        row = waiting_events.iloc[i]
        waiting_reason = row["Reason"]

        # Ignore rows where there is no actual waiting
        if not waiting_reason:
            continue

        waiting_time = waiting_times.iloc[i]
        if waiting_time is None:
            continue

        event_number += 1
        key = f"{waiting_reason} ({event_number})"

        # Store
        waiting_events_dict[key] = waiting_time

    return waiting_events_dict


def get_accessibility_info(vessel, origin, waterways, terminal, berth, delay = pd.Timedelta(seconds = 0)):
    df_tidal_availability_per_waterway = get_tidal_availability_info(vessel, waterways, delay)
    df_terminal_availability = get_terminal_availability_info(vessel, origin, terminal, berth, delay)
    df_waterway_availability_per_waterway, conflicts_dfs = get_waterway_availability_info(vessel, origin, waterways, delay)
    
    #Combine the dataframes
    current_time = datetime.datetime.fromtimestamp(vessel.env.now) - pd.Timedelta(hours=24)
    dfs = []
    for _, waterway_info in waterways.iterrows():
        waterway_name = waterway_info.waterway_name
        df_tidal_availability = df_tidal_availability_per_waterway[waterway_name]
        df_waterway_availability = df_waterway_availability_per_waterway[waterway_name]

        port_availability_df = pd.concat(
            [
                df_tidal_availability,
                df_terminal_availability,
                df_waterway_availability,
            ]
        )
        port_availability_df = (port_availability_df
            .sort_index()
            .ffill()
            .bfill()
        )

        port_availability_df.columns = pd.MultiIndex.from_product(
            [[waterway_name], port_availability_df.columns]
        )

        dfs.append(port_availability_df)

    port_availability_per_waterway = pd.concat(dfs, axis=1)
    return port_availability_per_waterway, conflicts_dfs


def find_waterways_to_be_passed(vessel, route = None):
    passing_waterways = pd.DataFrame(
        columns = ['waterway_name', 'waterway', 'start_node', 'stop_node','time_sailing_start', 'time_sailing_stop'],
        )

    route_start_index = vessel.position_on_route
    if route is None:
        route_start_index = 0
        route = vessel.route

    current_time = datetime.datetime.fromtimestamp(vessel.env.now)
    time_sailing_start = current_time
    for index, node in enumerate(route):
        next_node = node
        previous_node = node
        if index:
            previous_index = index - 1
            previous_node = route[previous_index]

        previous_waterways = []
        if "Waterway" in vessel.env.graph.nodes[previous_node]:
            previous_waterways = vessel.env.graph.nodes[previous_node]["Waterway"]

        next_waterways = []
        if "Waterway" in vessel.env.graph.nodes[next_node]:
            next_waterways = vessel.env.graph.nodes[next_node]["Waterway"]

        common_waterways = list(set(previous_waterways) & set(next_waterways))
        for waterway in common_waterways:
            if waterway.name in passing_waterways.waterway_name.values:
                continue
            _, waterway_route, waterway_edge_route = get_waterway_orientation(waterway, vessel)
            waterway_start_node, waterway_stop_node = waterway_route[0], waterway_route[-1]
            waterway_route_start_index = route.index(waterway_start_node)
            edge_route_to_waterway = vessel.edge_route[route_start_index:waterway_route_start_index]
            sailing_time_to_waterway, _ = get_sailing_time(vessel, edge_route_to_waterway)
            last_message = pd.DataFrame(vessel.logbook).iloc[-1] if len(vessel.logbook) > 0 else None
            if last_message is not None and 'Sailing' in last_message.Message:
                start_time_sailing_on_current_node = last_message.Timestamp
                sailing_time_on_current_edge = current_time - start_time_sailing_on_current_node
                sailing_time_to_waterway -= sailing_time_on_current_edge.total_seconds()

            if passing_waterways.empty and waterway_start_node != route[0]:
                index = 0
                start_node = route[0]
                stop_node = waterway_start_node
                time_sailing_stop = time_sailing_start + pd.Timedelta(seconds = sailing_time_to_waterway)
                passing_waterways.loc[index, :] = [
                    'trip_start', None, start_node, stop_node, time_sailing_start, time_sailing_stop]

            if passing_waterways.empty and waterway_start_node != route[0]:
                index = 0
                start_node, stop_node = route[0], waterway_start_node
                time_sailing_start = current_time
                sailing_time_on_waterway, _ = get_sailing_time(vessel, vessel.edge_route)
                time_sailing_stop = time_sailing_start + pd.Timedelta(seconds = sailing_time_on_waterway)
                passing_waterways.loc[index, :] = [
                    'Waterway Approach', None, start_node, stop_node, time_sailing_start, time_sailing_stop]
            
            index = len(passing_waterways)
            time_sailing_start += pd.Timedelta(seconds = sailing_time_to_waterway)
            sailing_time_on_waterway, _ = get_sailing_time(vessel, waterway_edge_route)
            time_sailing_stop = time_sailing_start + pd.Timedelta(seconds = sailing_time_on_waterway)
            passing_waterways.loc[index, :] = [
                waterway.name, waterway, waterway_start_node, waterway_stop_node, time_sailing_start, time_sailing_stop]
            route_start_index = route.index(waterway_stop_node)
            time_sailing_start = time_sailing_stop
  
    if passing_waterways.empty:
        index = 0
        start_node, stop_node = route[0], route[-1]
        time_sailing_start = current_time
        sailing_time_on_waterway, _ = get_sailing_time(vessel, vessel.edge_route)
        time_sailing_stop = time_sailing_start + pd.Timedelta(seconds = sailing_time_on_waterway)
        passing_waterways.loc[index, :] = [
            'Waterway', None, start_node, stop_node, time_sailing_start, time_sailing_stop]
    elif waterway_stop_node != route[-1]:
        index = len(passing_waterways)
        start_node, stop_node = waterway_stop_node, route[-1]
        route_over_waterway = route[route_start_index:]
        edge_route_over_waterway = node_path_to_edge_path(vessel.env.graph, route_over_waterway)
        sailing_time_on_waterway, _ = get_sailing_time(vessel, edge_route_over_waterway)
        time_sailing_stop = time_sailing_start + pd.Timedelta(seconds = sailing_time_on_waterway)
        passing_waterways.loc[index, :] = [
            'Waterway Limit', None, start_node, stop_node, time_sailing_start, time_sailing_stop]

    passing_waterways['time_sailing_start'] = pd.to_datetime(passing_waterways['time_sailing_start'])
    passing_waterways['time_sailing_stop'] = pd.to_datetime(passing_waterways['time_sailing_stop'])
    passing_waterways['sailing_time_to_waterway'] = passing_waterways['time_sailing_start'] - passing_waterways.loc[0, 'time_sailing_start']
    return passing_waterways


def get_waterway_availability_info(
    vessel,
    origin,
    waterways,
    delay=pd.Timedelta(seconds=0),
):
    availability_dfs = []
    conflicts_dfs = []

    for _, waterway_info in waterways.iterrows():
        waterway = waterway_info.waterway
        waterway_name = waterway_info.waterway_name

        current_time = datetime.datetime.fromtimestamp(
            vessel.env.now
        )

        if waterway is not None:
            availability_df, conflict_df = (
                waterway.check_waterway_availability_info(
                    vessel,
                    origin,
                    delay,
                )
            )
            availability_df.columns = pd.MultiIndex.from_tuples(
                [(waterway_name, "Traffic")],
                names=["waterway_name", ""],
            )

        else:
            availability_df = pd.DataFrame(
                { (waterway_name, "Traffic"): [True] },
                index=pd.DatetimeIndex(
                    [current_time], name="time"
                ),
            )
            availability_df.columns = pd.MultiIndex.from_tuples(
                availability_df.columns,
                names=["waterway_name", ""],
            )

            conflict_df = pd.DataFrame(columns=[
                "time_start",
                "time_stop",
                "edge",
                "type",
                "vessel",
                "rule"
                ], 
                index=pd.DatetimeIndex(
                    [], name="time"
                )
            )

        availability_dfs.append(availability_df)
        conflicts_dfs.append(conflict_df)

    df_waterways_availability = pd.concat(availability_dfs, axis=1)
    df_waterways_availability = (df_waterways_availability.sort_index().ffill().bfill())
    return df_waterways_availability, conflicts_dfs


def check_if_route_contains_restrictions(vessel):
    contains_restriction = False
    for edge in vessel.edge_route:
        node_start, node_end = edge[:2]
        if 'Depth_restriction' in vessel.env.graph.nodes[node_start].keys():
            contains_restriction = True
            break
        elif 'Depth_restriction' in vessel.env.graph.nodes[node_end].keys():
            contains_restriction = True
            break
        elif 'Depth_restriction' in vessel.env.graph.edges[edge].keys():
            contains_restriction = True
            break
    return contains_restriction


def get_tidal_availability_info(vessel, waterways, delay = pd.Timedelta(seconds=0)):
    tidal_window_results = vessel.tidal_window_calculations[vessel.trip_id]
    current_time = datetime.datetime.fromtimestamp(vessel.env.now) + delay
    frames = []
    if tidal_window_results is not None and not tidal_window_results.empty:
        for waterway_name, sub_trip in tidal_window_results.iterrows():
            df_tidal_availability = (
                sub_trip["tidal_accessibility"][["Accessibility"]]
                .eq("Accessible")
                .rename(columns={"Accessibility": "Tide"})
            )

            # convert to MultiIndex: (waterway_name, Tide)
            df_tidal_availability.columns = pd.MultiIndex.from_product(
                [[waterway_name], df_tidal_availability.columns]
            )

            frames.append(df_tidal_availability)

    if not len(frames):
        for waterway in waterways.waterway_name:
            df_tidal_availability_waterway = pd.DataFrame(columns = [waterway])
            df_tidal_availability_waterway.loc[current_time, :] = True
            frames.append(df_tidal_availability_waterway)
    
    df_tidal_availability_waterways = pd.concat(frames, axis=1)
    return df_tidal_availability_waterways


def provide_trajectory(vessel, node_1, node_2):
    nodes = get_shortest_route(vessel.env.graph, node_1, node_2, vessel)
    final_geometry = None
    for edge in zip(nodes[:-1], nodes[1:]):
        geom = vessel.env.graph.edges[edge[0], edge[1]]["geometry"]
        if final_geometry is None:
            final_geometry = geom
        else:
            multi_line = shapely.geometry.MultiLineString([final_geometry, geom])
            final_geometry = shapely.ops.linemerge(multi_line)
    return final_geometry


def provide_waiting_time_for_inbound_tidal_window(vessel, route, time_start=None, time_stop=None, duration = pd.Timedelta(days = 5), delay=0):
    """Function: calculates the time that a vessel has to wait depending on the available tidal windows

    Input:
        - vessel: an identity which is Identifiable, Movable, and Routeable, and has VesselProperties
        - route: a list of strings that resemble the route of the vessel (can be different than the vessel.route)
        - delay: a delay that can be included to calculate a future situation

    """
    from opentnsim.port.calculations import calculate_tidal_windows

    if vessel.tidal_window_calculation_duration is not None:
        duration = vessel.tidal_window_calculation_duration

    # Create sub-routes based on anchorage areas on the route
    if not time_start:
        time_start = pd.Timestamp(datetime.datetime.fromtimestamp(vessel.env.now)).to_datetime64()
    if not time_stop:
        time_stop = pd.Timestamp(datetime.datetime.fromtimestamp(vessel.env.now + duration.total_seconds())).to_datetime64()

    _, tidal_windows = calculate_tidal_windows(vessel, route, time_start, time_stop, delay)

    waiting_time = pd.Timedelta('NaT')
    for window in tidal_windows:
        if time_start > window[1]:
            continue
        if time_start >= window[0]:
            waiting_time = pd.Timedelta(0, "s")
        else:
            waiting_time = window[0] - time_start
        break

    waiting_time = waiting_time.total_seconds()
    return waiting_time


def provide_waiting_time_for_outbound_tidal_window(vessel, route, delay=0):
    vessel.bound = "outbound"
    vessel._T -= vessel.metadata["(un)loading"][0]
    waiting_time = provide_waiting_time_for_inbound_tidal_window(vessel, route=route, delay=delay)
    vessel._T += vessel.metadata["(un)loading"][0]
    vessel.bound = "inbound"
    return waiting_time


def add_ukc_policy_to_node(env, node, rules):

    if "Depth_restriction" not in env.graph.nodes[node]:
        env.graph.nodes[node]["Depth_restriction"] = RuleEngine(default = lambda v: 0.0)
        env.graph.nodes[node]["Depth_restriction_at_distance"] = 0.

    for rule in rules:
        env.graph.nodes[node]["Depth_restriction"].add_rule(
            condition=rule.condition,
            policy=rule.policy,
            name=rule.name,
        )


def add_ukc_policy_to_edge(graph, edge, rules, distance_of_series = None):

    u, v = edge[:2]

    edge_route = [edge]
    if not graph.has_edge(u, v):
        raise ValueError(f"Edge ({edge}) does not exist.")
    
    if distance_of_series is None:
        distance_of_series = graph.edges[edge]['length_m']/2
    
    distance_of_series_rev = graph.edges[edge]['length_m'] - distance_of_series
    for edge in edge_route:
        if "Depth_restriction" not in graph.edges[edge]:
            graph.edges[edge]["Depth_restriction"] = RuleEngine(default = lambda v: 0.0)

            # the distance of the series from the start of the edge depends on the direction in which the edge is sailed
            # (e = the edge of the vessel): edge is a default argument so that it keeps the value of this pass of the loop
            def distance_of_series_on_edge(e, edge=edge):
                if e == edge:
                    return distance_of_series
                return distance_of_series_rev

            graph.edges[edge]["Depth_restriction_at_distance"] = distance_of_series_on_edge
    
        for rule in rules:
            graph.edges[edge]["Depth_restriction"].add_rule(
                condition=rule.condition,
                policy=rule.policy,
                name=rule.name,
            )


def add_traffic_encountering_restriction_to_edge(
        graph, 
        edge, 
        rules, 
        name = "Traffic_encountering_restriction",
        default_value = TrafficRules.allowed,
    ):

    u, v = edge[:2]

    edge_route = [edge]
    if not graph.has_edge(u, v):
        raise ValueError(f"Edge ({edge}) does not exist.")

    directed_graph = graph.is_directed()
    for edge in edge_route:
        index = 0
        while True:
            if name not in graph.edges[edge]:
                graph.edges[edge][name] = RuleEngine(default = default_value)
            
            for rule in rules:
                graph.edges[edge][name].add_rule(
                    condition=rule.condition,
                    policy=rule.policy,
                    name=rule.name,
                )

            if not index and directed_graph:
                index += 1
                edge = (edge[1], edge[0]) + edge[2:]
                continue
            break

def add_traffic_overtaking_restriction_to_edge(graph, edge, rules, name = "Traffic_overtaking_restriction"):
    add_traffic_encountering_restriction_to_edge(graph, edge, rules, name = name)

def add_traffic_reservation_to_edge(graph, edge, rules, name = "Traffic_reservation"):
    add_traffic_encountering_restriction_to_edge(graph, edge, rules, name = name)

def add_traffic_encountering_exception_to_edge(graph, edge, rules, name = "Traffic_encountering_exception"):
    add_traffic_encountering_restriction_to_edge(graph, edge, rules, name = name, default_value = TrafficRules.prohibited)

def add_traffic_overtaking_exception_to_edge(graph, edge, rules, name = "Traffic_overtaking_restriction"):
    add_traffic_encountering_exception_to_edge(graph, edge, rules, name = name)


def parse_rule(fn):
    """Translate the condition of a rule into a tree of nodes (see RuleParser) that RuleEngine.overview shows

    Parameters
    ----------
    fn : callable
        the condition of a rule: a lambda or a function that consists of a single return statement

    Returns
    -------
    tree : Node
        the condition as a tree. Restriction functions that are called in the condition are expanded.

    Raises
    ------
    OSError, TypeError, SyntaxError, ValueError
        if the source of the condition is not available or the condition is not a single expression
    """
    expression = extract_return_expr(fn)
    parser = RuleParser(namespace=function_namespace(fn))
    return parser.visit(expression)


def render_rule(node, indent=0):
    """Text of the tree of a rule condition (see parse_rule), indented with two spaces per level"""
    return node.render(indent)


def extract_return_expr(fn):
    """Return the expression that a function returns, as syntax tree

    Parameters
    ----------
    fn : callable
        a lambda, or a function that consists of a single return statement (and optionally a docstring)

    Returns
    -------
    expression : ast.expr
        the body of the lambda, or the value of the return statement

    Raises
    ------
    OSError, TypeError
        if the source of the function is not available (e.g. a function that is defined interactively)
    SyntaxError, ValueError
        if the function is not a lambda or a single return statement, or if its source cannot be interpreted
    """
    # inspect.getsource returns the complete lines of the definition. For a function this is its def block. For a lambda it
    # is all the lines of the statement that the lambda is part of, which can contain other code, and even other lambdas.
    source = textwrap.dedent(inspect.getsource(fn))

    if fn.__name__ == "<lambda>":
        # every lambda has this name, so the lambda of this function has to be found in the source
        lambdas = _find_lambdas(source)
        if not lambdas:
            raise ValueError(f"Cannot find the lambda of {fn} in its source: {source!r}")
        return _select_lambda(lambdas, fn).body

    # a function can only be shown as an expression if it is: [docstring] + return <expression>. A function with more
    # statements (if, for, assignments, ...) cannot be shown as an expression: showing only its first return would be wrong.
    tree = ast.parse(source)
    for node in ast.walk(tree):
        is_function = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        if not is_function or node.name != fn.__name__:
            continue

        statements = [statement for statement in node.body if not _is_docstring(statement)]
        only_statement = statements[0] if len(statements) == 1 else None
        if isinstance(only_statement, ast.Return) and only_statement.value is not None:
            return only_statement.value
        raise ValueError(f"The function {fn.__name__} does not consist of a single return statement.")

    raise ValueError(f"Cannot find the function {fn.__name__} in its source.")


def _is_docstring(statement):
    """Whether a statement of a function body is a docstring (or another string that is not used)"""
    if not isinstance(statement, ast.Expr):
        return False
    value = statement.value
    return isinstance(value, ast.Constant) and isinstance(value.value, str)


def _find_lambdas(source):
    """All lambdas in the source of a lambda function.

    The source of a lambda is the whole line(s) it is on, so it can contain several lambdas (e.g. a condition and a policy),
    or only a part of a larger statement (e.g. an entry of a dictionary), which cannot be parsed as a whole.
    """
    # Case 1: the source is valid Python. This is the usual way to define a rule, e.g. in a notebook:
    #     condition=lambda vessels: any(restriction(v1, v2) for v1, v2 in combinations(vessels, 2)),
    # Python reads this as an assignment of a tuple with the lambda, so every lambda in the syntax tree is a candidate.
    try:
        tree = ast.parse(source)
    except SyntaxError:
        tree = None

    if tree is not None:
        lambdas = [node for node in ast.walk(tree) if isinstance(node, ast.Lambda)]
        if lambdas:
            return lambdas

    # Case 2: the source is a line of a larger statement, e.g. the entry of a dictionary:
    #     ('a', 'b'): [Rule(condition=lambda vessel: vessel.T > 5, policy=TrafficRules.prohibited)],
    # This is not valid Python on its own (SyntaxError), so look for the places where a lambda starts and read the
    # expression that starts there.
    lambdas = []
    for match in re.finditer(r"\blambda\b", source):
        lam = _parse_lambda_starting_at(source, match.start())
        if lam is not None:
            lambdas.append(lam)
    return lambdas


def _parse_lambda_starting_at(source, start):
    """The lambda that starts at a position in the source: the longest piece of source from there that is an expression"""
    # Where the lambda ends is not known: in
    #     lambda vessel: vessel.T > 5, policy=TrafficRules.prohibited)],
    # the lambda ends at the comma, but the text that follows is not valid Python. Try the whole rest of the source first
    # and make it shorter until it can be parsed. The first piece that can be parsed is the longest one, so the lambda is
    # never cut short ('lambda vessel: vessel.T' is also valid, but it is only a part of the lambda).
    # The source is only a few lines, so trying every length is fast enough.
    for end in range(len(source), start, -1):
        piece = source[start:end].strip()
        try:
            expression = ast.parse(piece, mode="eval").body
        except SyntaxError:
            continue

        if isinstance(expression, ast.Tuple) and expression.elts:
            # 'lambda vessel: vessel.T > 5, policy' is valid as a tuple of the lambda and 'policy': the lambda is the first element
            expression = expression.elts[0]
        if isinstance(expression, ast.Lambda):
            return expression
        return None
    return None


def _lambda_parameter_names(lam):
    """The names of the parameters (without *args and **kwargs) of a lambda in a syntax tree"""
    arguments = lam.args
    parameters = arguments.posonlyargs + arguments.args + arguments.kwonlyargs
    return tuple(parameter.arg for parameter in parameters)


def _has_same_code(lam, code):
    """Whether a lambda in a syntax tree compiles to the same bytecode as a code object"""
    # The bytecode of a lambda does not depend on where it is in the source, so the lambda from the source compiles to the
    # same bytecode as the lambda function that is running. This tells apart lambdas that have the same parameters, e.g. a
    # condition and a policy on one line: 'lambda v: v.T > 5, lambda v: 0'.
    expression = ast.Expression(body=copy.deepcopy(lam))
    ast.fix_missing_locations(expression)
    try:
        compiled = compile(expression, "<rule>", "eval")
    except (SyntaxError, ValueError, TypeError):
        return False

    # the code of the lambda is a constant of the compiled expression
    inner = None
    for constant in compiled.co_consts:
        if inspect.iscode(constant):
            inner = constant
            break
    if inner is None:
        return False

    # the bytecode refers to names by their index in co_names, so the names have to be the same as well
    same_bytecode = inner.co_code == code.co_code
    same_names = inner.co_names == code.co_names
    return same_bytecode and same_names


def _select_lambda(lambdas, fn):
    """The lambda from the candidates in the source that belongs to the lambda function

    The candidates are filtered by the names of the parameters, then by the bytecode.
    """
    code = fn.__code__

    # 1. the parameters: 'lambda vessel: ...' and 'lambda a, b: ...' cannot be the same lambda
    number_of_parameters = code.co_argcount + code.co_kwonlyargcount
    parameter_names = code.co_varnames[:number_of_parameters]
    candidates = [lam for lam in lambdas if _lambda_parameter_names(lam) == parameter_names]
    if not candidates:
        candidates = lambdas

    # 2. the bytecode. A lambda that uses variables of the function it is defined in (a closure) compiles differently when
    # it is compiled on its own, so it is not recognised. Then the first candidate is used, which is the right one if the
    # lambda is the only one with these parameters.
    for lam in candidates:
        if _has_same_code(lam, code):
            return lam
    return candidates[0]


def get_vessel_direction_with_waterway(routeA, routeB):
    shared = set(routeA) & set(routeB)

    A_shared = [n for n in routeA if n in shared]
    B_shared = [n for n in routeB if n in shared]

    direction = 0 if A_shared == B_shared else 1
    return direction


def get_waterway_orientation(waterway, vessel, route = None):
    if route is None:
        route = vessel.route
    waterway_route = waterway.route
    waterway_edge_route = waterway.edge_route
    direction = get_vessel_direction_with_waterway(waterway_route, route)
    if direction:
        waterway_route = waterway.route_reversed
        waterway_edge_route = waterway.edge_route_reversed
    return direction, waterway_route, waterway_edge_route


def get_waterway(vessel, edge):
    waterway = None
    node_A, node_B = edge[:2]
    node_info_A = vessel.env.graph.nodes[node_A]
    waterways_A = []
    if 'Waterway' in node_info_A:
        waterways_A = node_info_A['Waterway']

    node_info_B = vessel.env.graph.nodes[node_B]
    waterways_B = []
    if 'Waterway' in node_info_B:
        waterways_B = node_info_B['Waterway']

    waterways = list(set(waterways_A) & set(waterways_B))
    if not len(waterways):
        return None
    if len(waterways) > 1:
        raise ValueError(
            f"There are overlapping waterways on edge ({edge}), which is not supported."
        )
    waterway = waterways[0]
    return waterway


def classify_tidal_access(tidal_windows):
    """Classify tidal accessibility based on the total number of windows.

    Rules:
        0 windows: Unable to enter the port.
        1–2 windows: Not tide-bound.
        More than 2 windows: Tide-bound.

    Args:
        tidal_windows: An iterable of lists of tidal windows,
            potentially from multiple rows for the same waterway.

    Returns:
        The tidal accessibility classification.
    """
    n_windows = sum(len(windows) for windows in tidal_windows)

    if n_windows == 0:
        return "unable_to_enter"
    if n_windows <= 2:
        return "not_tide_bound"
    return "tide_bound"


def check_berth_can_host_vessel(berth, vessel):
    #TODO: we should build in a better check
    berth_can_host_vessel = True
    if berth is not None:
        berth_can_host_vessel = berth.berth_length >= vessel.L
    return berth_can_host_vessel


def check_vessel_is_tide_bound(vessel, route = None, start_time = pd.Timestamp('NaT'), duration = pd.Timedelta(days = 5)):
    from opentnsim.port.calculations import calculate_minimum_waiting_time_for_tidal_window,  calculate_tidal_windows
    if pd.isna(start_time):
        start_time = datetime.datetime.fromtimestamp(vessel.env.now)
    time_start = np.datetime64(start_time - np.timedelta64(12,'h'))
    edge_route = node_path_to_edge_path(vessel.env.graph, route)
    sailing_time, _ = get_sailing_time(vessel, edge_route)
    if vessel.tidal_window_calculation_duration is not None:
        duration = vessel.tidal_window_calculation_duration

    sailing_time = max(pd.Timedelta(seconds=sailing_time), duration)
    time_end = np.datetime64(start_time + sailing_time)
    has_tidal_window_policy = check_if_route_contains_restrictions(vessel)
    tidal_window_results = pd.DataFrame(columns=["Accessibility"])
    vessel_can_reach_berth = True
    is_tide_bound = False
    tidal_waiting_time = pd.Timedelta(seconds = 0.)
    if not has_tidal_window_policy:
        return vessel_can_reach_berth, is_tide_bound, tidal_waiting_time, tidal_window_results, sailing_time

    tidal_window_results = calculate_tidal_windows(vessel, route, time_start, time_end)
    tidal_windows = (
        tidal_window_results
        .groupby("waterway")["tidal_windows"]
        .apply(classify_tidal_access)
    )
    
    vessel_can_reach_berth = ~tidal_windows.eq("unable_to_enter").any()
    is_tide_bound = tidal_windows.eq("tide_bound").any()
    tidal_waiting_time = pd.Timedelta(seconds = 0)
    if is_tide_bound:
        tidal_waiting_time = (
            tidal_window_results.groupby("waterway")["tidal_windows"]
            .apply(lambda s: calculate_minimum_waiting_time_for_tidal_window(
                vessel, sum(s, []), time_start=start_time
            ))
            .max()
        )
    
    return vessel_can_reach_berth, is_tide_bound, tidal_waiting_time, tidal_window_results, sailing_time


def sort_port_trips(port, terminals):
    """
    Sort port.vessel_trips using:
    1. Accepted rows first, preserving their original relative order.
    2. Planned rows sorted by terminal dependencies.
    3. Earliest port arrival time among eligible planned operations.

    Dependencies take precedence over arrival time for planned rows.
    Cycles are broken deterministically.

    Returns
    -------
    sorted_trips : pd.DataFrame
        The complete sorted trip planning.

    changed_trips : pd.DataFrame
        Planned rows from the first position where the overall row
        order differs from the original order, excluding accepted rows.
        Empty if unchanged.
    """

    arrival_col = "time_arrival_at_port"
    vessel_col = "vessel_id"
    operation_col = "operation_id"
    dependency_col = "operation_waiting_for"
    status_col = "status"
    original_col = "_original_position"
    normalized_status_col = "_normalized_status"

    trips = port.vessel_trips.copy()

    if trips.empty:
        return trips.copy(), trips.copy()

    # Track original row positions independently of index labels.
    trips[original_col] = range(len(trips))

    trips[arrival_col] = pd.to_datetime(
        trips[arrival_col], errors="coerce"
    )

    # Normalize status values.
    trips[normalized_status_col] = (
        trips[status_col]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Separate accepted, planned, and other rows.
    # Accepted rows retain their original relative order.
    accepted_trips = trips[
        trips[normalized_status_col] == "accepted"
    ].copy()

    planned_trips = trips[
        trips[normalized_status_col] == "planned"
    ].copy()

    other_trips = trips[
        ~trips[normalized_status_col].isin(
            ["accepted", "planned"]
        )
    ].copy()

    # Earliest arrival time for each vessel.
    arrival = trips.groupby(vessel_col)[arrival_col].min()

    # Collect berth planning from all terminals.
    planning_frames = []
    planned_vessels = set(
        planned_trips[vessel_col].dropna()
    )

    for _, terminal in terminals.items():
        berth_planning = terminal.berth_planning

        if berth_planning is not None and not berth_planning.empty:
            required_cols = [
                operation_col,
                vessel_col,
                dependency_col,
            ]

            if all(
                col in berth_planning.columns
                for col in required_cols
            ):
                planning = berth_planning.loc[
                    berth_planning[vessel_col].isin(
                        planned_vessels
                    ),
                    required_cols,
                ].copy()

                if not planning.empty:
                    planning_frames.append(planning)

    # Sort planned rows by arrival if no terminal planning exists.
    if not planning_frames:
        sorted_planned = planned_trips.sort_values(
            [arrival_col, original_col],
            kind="stable",
            na_position="last",
        ).copy()

    else:
        operations = pd.concat(
            planning_frames,
            ignore_index=True,
        ).drop_duplicates(
            subset=operation_col,
            keep="first",
        )

        ops = operations.set_index(
            operation_col
        ).to_dict("index")

        operation_ids = set(ops)

        predecessors = defaultdict(set)
        successors = defaultdict(set)

        # Build the dependency graph for planned operations.
        for operation_id, operation in ops.items():
            dependency = operation.get(dependency_col)

            if (
                pd.notna(dependency)
                and dependency in operation_ids
                and dependency != operation_id
            ):
                predecessors[operation_id].add(dependency)
                successors[dependency].add(operation_id)

        def priority(operation_id):
            vessel_id = ops[operation_id][vessel_col]
            time = arrival.get(vessel_id, pd.NaT)

            if pd.isna(time):
                time = pd.Timestamp.max

            return (
                time,
                str(operation_id),
                type(operation_id).__name__,
                repr(operation_id),
            )

        remaining = set(operation_ids)
        ready = []
        ordered_operations = []

        # Start with operations that have no unresolved dependencies.
        for operation_id in operation_ids:
            if not predecessors[operation_id]:
                heapq.heappush(
                    ready,
                    (priority(operation_id), operation_id),
                )

        while remaining:
            while ready and ready[0][1] not in remaining:
                heapq.heappop(ready)

            if ready:
                _, operation_id = heapq.heappop(ready)
            else:
                # Cycle: choose a deterministic fallback.
                operation_id = min(
                    remaining,
                    key=priority,
                )

            remaining.remove(operation_id)
            ordered_operations.append(operation_id)

            for next_operation in successors[operation_id]:
                predecessors[next_operation].discard(
                    operation_id
                )

                if (
                    next_operation in remaining
                    and not predecessors[next_operation]
                ):
                    heapq.heappush(
                        ready,
                        (
                            priority(next_operation),
                            next_operation,
                        ),
                    )

        # Convert operation order into vessel order.
        vessel_order = list(dict.fromkeys(
            ops[operation_id][vessel_col]
            for operation_id in ordered_operations
        ))

        rank = {
            vessel_id: index
            for index, vessel_id in enumerate(vessel_order)
        }

        planned_trips["_rank"] = (
            planned_trips[vessel_col]
            .map(rank)
            .fillna(len(rank))
        )

        sorted_planned = (
            planned_trips.sort_values(
                ["_rank", arrival_col, original_col],
                kind="stable",
                na_position="last",
            )
            .drop(columns=["_rank"])
        )

    # Accepted rows first, then other statuses, then planned rows.
    sorted_trips = pd.concat(
        [
            accepted_trips,
            other_trips,
            sorted_planned,
        ],
        ignore_index=True,
    )

    # Find the first position where the overall row order differs.
    original_positions = sorted_trips[
        original_col
    ].to_numpy()

    changed_indices = [
        i
        for i, (actual, expected) in enumerate(
            zip(
                original_positions,
                range(len(sorted_trips)),
            )
        )
        if actual != expected
    ]

    if changed_indices:
        first_changed = changed_indices[0]

        # Keep only planned rows from the first changed position onward.
        changed_trips = sorted_trips.iloc[
            first_changed:
        ].copy()

        changed_trips = changed_trips[
            changed_trips[normalized_status_col] == "planned"
        ].copy()

    else:
        changed_trips = sorted_trips.iloc[0:0].copy()

    # Remove temporary columns from both outputs.
    temporary_cols = [
        original_col,
        normalized_status_col,
    ]

    sorted_trips = sorted_trips.drop(
        columns=temporary_cols
    )

    changed_trips = (
        changed_trips
        .drop(columns=temporary_cols)
        .reset_index(drop=True)
    )

    return sorted_trips.reset_index(drop=True), changed_trips


def find_berth_based_on_name(terminal, berth_name):
    selected_berth = None
    for berth in terminal.berths.items:
        if berth.name == berth_name:
            selected_berth = berth
            break
    return selected_berth


def get_berth_availability_without_vessel(vessel, berth, berth_availability = None):
    from opentnsim.port.mixins.berth import IsQuay, IsJetty

    terminal = berth.terminal
    if berth_availability is None:
        terminal_berth_availability = berth.terminal.berth_availability.copy()
        berth_availability = terminal_berth_availability[berth.name]
    
    # corrct the berth availability for the vessel (if vessel was already assigned, then remove this vessel from the availability)
    if vessel.berth_operation_id in terminal.berth_planning.operation_id.values and vessel.berth == berth:
        index = terminal.berth_planning[terminal.berth_planning.operation_id == vessel.berth_operation_id].iloc[-1].name
        eta_berth = (terminal.berth_planning.loc[index, 'ETA_berth']).round('s')
        etd_berth = (terminal.berth_planning.loc[index, 'ETD_berth']).round('s')
        mask = (berth_availability.index >= eta_berth)&(berth_availability.index < etd_berth)
        if isinstance(berth, IsQuay):
            berth_availability.loc[mask] += vessel.L
        elif isinstance(berth, IsJetty):
            berth_availability.loc[mask] += 1

    return berth_availability


def get_berth_availability_info(vessel, origin, berth, delay = pd.Timedelta(seconds = 0), bool = True):
    from opentnsim.port.calculations import calculate_sailing_time_to_berth
    from opentnsim.port.mixins.berth import IsQuay

    # get availability
    berth_availability = berth.terminal.berth_availability[berth.name]

    # correct the berth availability for the vessel (if vessel was already assigned, then remove this vessel from the availability)
    berth_availability = get_berth_availability_without_vessel(vessel, berth, berth_availability)

    # calculate sailing time to berth
    sailing_time_to_berth = pd.Timedelta(seconds = 0)
    if origin != berth.node:
        sailing_time_to_berth = calculate_sailing_time_to_berth(vessel, origin, berth)

    berth_availability.index -= sailing_time_to_berth + delay

    # get future availability of fit berths
    if bool:
        if isinstance(berth, IsQuay):
            berth_availability = (berth_availability >= vessel.L)
        else:
            berth_availability = (berth_availability > 0)
    return berth_availability


def get_terminal_berths_availability(vessel, origin, terminal, berths = None, delay = pd.Timedelta(seconds = 0), bool = True):
    if not berths:
        berths = terminal.berths.items
    
    terminal_berth_availability = pd.DataFrame()
    for berth in berths:
        berth_availability = get_berth_availability_info(vessel, origin, berth, delay, bool)
        terminal_berth_availability[berth.name] = berth_availability
    
    terminal_berth_availability = (terminal_berth_availability
        .sort_index()
        .ffill()
        .bfill()
    )
    return terminal_berth_availability


def get_terminal_availability_info(vessel, origin, terminal, berth = None, delay = pd.Timedelta(seconds = 0)):
    terminal_availability = pd.DataFrame()
    if berth is not None:
        terminal_availability = terminal.provide_terminal_availability_info(vessel, origin, berth, delay)
    return terminal_availability


def check_for_conflicts(waterway, edge, vessels, conflict_type = 'encountering'):
    """Checks if two encountering vessels are in conflict at an edge

    Parameters
    ----------
    edge: tuple of str
        the edge name of the vessel in env.graph.edges
    vessels: list of Vessel object
        the vessels for which it has to be checked if they are in conflict at the edge

    Returns
    -------
    conflict: int
        1 if there is a conflict else 0
    rules: list of Rule objects
        rule(s) that cause the conflict
    exceptions: list of Rule objects
        exception(s) that prevent a conflict
    conflict_type: str, optional
        'encountering' or 'overtaking'
    """
    conflict = False
    rules = []
    exceptions = []

    # check if one of the vessels reserved the channel
    channel_reserved = False
    if "Traffic_reservation" in waterway.env.graph.edges[edge].keys():
        for vessel in vessels:
            channel_reserved = next(iter(waterway.env.graph.edges[edge]["Traffic_reservation"].evaluate(vessel).values()))
            rules.extend(['reservation'])
            if channel_reserved:
                break

    if channel_reserved:
        conflict = True
        return conflict, rules, exceptions

    # determine if there is a restriction (based on rules)
    if f"Traffic_{conflict_type}_restriction" in waterway.env.graph.edges[edge].keys():
        restrictions = waterway.env.graph.edges[edge][f"Traffic_{conflict_type}_restriction"].evaluate(vessels)
        rules = [rule for rule, value in restrictions.items() if value == 0]
        conflict = True if rules else False

    # determine if there is an exception on the rule (based on exceptions)
    if conflict and f"Traffic_{conflict_type}_exception" in waterway.env.graph.edges[edge].keys():
        exceptions = waterway.env.graph.edges[edge][f"Traffic_{conflict_type}_exception"].evaluate(vessels)
        exceptions = [rule for rule, value in exceptions.items() if value == 0]
        if exceptions:
            rules = []

    # return conflict as int, together with list of rules and exceptions that are in action
    conflict = 1 if conflict else 0
    return conflict, rules


def get_waterway_passage_information_for_vessel(waterway, vessel, origin, delay = pd.Timedelta(seconds=0.)):
    """Gets the waterway passage information for a vessel

    Parameters
    ----------
    waterway: IsWaterway object
        the waterway the vessel is passing
    vessel: obj
        the vessel object that is WaterwayTranversable
    origin: str
        the node name of the origin of the vessel in env.graph.nodes
    delay: pandas.Timedelta
        the delay of the vessel

    Returns
    -------
    sailing_time_over_waterway_df: pandas.DataFrame
        sailing information per edge of the waterway, including: node_start, node_stop, edge, time_start, time_stop, distance, and duration
    direction: int
        the direction the vessel is passing the waterway: 0 or 1
    """
    # set the current time of the vessel
    current_time = pd.Timestamp(datetime.datetime.fromtimestamp(vessel.env.now))

    # determine node and edge route to waterway and over waterway
    direction, route_over_waterway, edge_route_over_waterway = get_waterway_orientation(waterway, vessel)
    waterway_start_node = route_over_waterway[0]
    route_to_waterway = get_shortest_route(waterway.env.graph, origin, waterway_start_node, vessel)
    edge_route_to_waterway = node_path_to_edge_path(vessel.env.graph, route_to_waterway)

    # determine the sailing time towards the waterway
    sailing_time_to_waterway, _ = get_sailing_time(vessel, edge_route_to_waterway, currently_sailing = True)
    sailing_time_to_waterway = pd.Timedelta(seconds=sailing_time_to_waterway)

    # determine time of passage start and stop
    time_passage_start = current_time + sailing_time_to_waterway + delay

    # get the sailing information over the waterway
    _, sailing_time_over_waterway_df = get_sailing_time(vessel, edge_route_over_waterway, currently_sailing= True)

    # add time_start and stop information to the sailing-time-over-waterway-dataframe
    sailing_time_over_waterway_df['time_start'] = (
        sailing_time_over_waterway_df['time']
        .shift(1)
        .fillna(0)
        .cumsum()
        .astype('timedelta64[s]'))
    sailing_time_over_waterway_df['time_stop'] = (
        sailing_time_over_waterway_df['time'].
        cumsum().
        astype('timedelta64[s]'))
    sailing_time_over_waterway_df['time_start'] += time_passage_start
    sailing_time_over_waterway_df['time_stop'] += time_passage_start

    # # add edge information to datafarme
    # edges = sailing_time_over_waterway_df['edge'].to_list()
    # if direction and waterway.env.graph.is_directed():
    #     edges = [(edge[1], edge[0]) + edge[2:] for edge in edges]

    # sailing_time_over_waterway_df['edge'] = edges
    return sailing_time_over_waterway_df, direction


def check_conflicts_for_vessel(waterway, vessel, direction):
    """Check if vessel has conflict
    
    Parameters
    ----------
    vessel: obj
        the vessel object that should be WaterwayTransversable
    
    Returns
    -------
    overtaking_conflicts: list of tuples with overtaking conflicts
        conflicts of vessel with another vessel in overtaking situation per edge, including: edge, time_start, time_stop, conflicting_vessel, vessel, rules, exceptions
    encountering_conflicts: list of tuples with encountering conflicts
        conflicts of vessel with another vessel in encountering situation per edge, including: edge, time_start, time_stop, conflicting_vessel, vessel, rules, exceptions
    """
    # set default output
    overtaking_conflicts = []
    encountering_conflicts = []

    # set current time
    current_time = datetime.datetime.fromtimestamp(vessel.env.now)
    directed_graph = waterway.env.graph.is_directed()

    # determine direction and priority
    vessel_direction = get_vessel_direction_with_waterway(waterway.route,vessel.route)
    vessel_priority = waterway.priority_rules(vessel) if waterway.priority_rules else 0

    # determine other prior planned vessels in vessel passages per edge dataframe
    passing_vessels_per_edge_df = waterway.vessel_edge_passages.copy()
    passing_vessels_per_edge_df = passing_vessels_per_edge_df[
        (passing_vessels_per_edge_df.vessel_id != vessel.id)&
        (passing_vessels_per_edge_df.time_stop >= current_time)
    ]

    # determine conflicts per edge pased on the other prior planned vessels passges per edge by looping over each edge
    vessel_by_id = dict(zip(waterway.env.vessels["id"], waterway.env.vessels["obj"]))
    for edge, group in passing_vessels_per_edge_df.groupby('edge'):
        # if no restrictions on edge -> continue (no conflicts on this edge)
        if ("Traffic_encountering_restriction" not in waterway.env.graph.edges[edge].keys() 
            and "Traffic_overtaking_restriction" not in waterway.env.graph.edges[edge].keys()):
            continue

        # loop over prior planned vessels per edge
        for _, vessel_event in group.iterrows():
            # determine prior planned vessel and its direction, priority, and status
            prior_planned_vessel = vessel_by_id.get(vessel_event['vessel_id'], None)
            if prior_planned_vessel is None:
                continue
            prior_planned_vessel_direction = vessel_event['direction']
            prior_planned_vessel_priority = waterway.vessel_passages.at[prior_planned_vessel.trip_id, 'priority']
            prior_planned_vessel_is_passing = waterway.vessel_passages.at[prior_planned_vessel.trip_id, 'is_passing']

            # if prior planned vessel has less priority than vessel and is not yet passing the waterway -> continue (no conflicts with this vessel)
            if vessel_priority > prior_planned_vessel_priority and not prior_planned_vessel_is_passing:
                continue

            # create list of the two vessels
            vessels = [prior_planned_vessel, vessel]

            # determine overtaking and encountering conflicts
            conflict_type = 'encountering'
            if prior_planned_vessel_direction == vessel_direction:
                conflict_type = 'overtaking'
                
            # determine restrictions and exceptions
            restriction, rules = check_for_conflicts(waterway, edge, vessels, conflict_type)

            # if no restriction applies -> continue (no conflicts between these vessels)
            if not restriction:
                continue

            # add to encountering conflict list,
            if conflict_type == 'encountering':    
                if direction and directed_graph:
                    edge = (edge[1], edge[0]) + edge[2:]
                t_start = vessel_event['time_start']
                t_stop = vessel_event['time_stop']
                encountering_conflicts.append((edge, t_start, t_stop, vessels[0], vessels[1], rules))

            # add to overtaking conflict list
            elif conflict_type == 'overtaking':  
                t_start = vessel_event['time_start'] - waterway.safety_margin
                t_stop = vessel_event['time_start'] + waterway.safety_margin
                overtaking_conflicts.append((edge, t_start, t_stop, vessels[0], vessels[1], rules))
                
    return encountering_conflicts, overtaking_conflicts