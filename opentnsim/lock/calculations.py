"""This module contains functions to perform calculations for lock operations."""
import math
import networkx as nx
import numpy as np
import pandas as pd

from shapely.geometry import Point, Polygon
from shapely import affinity
import datetime
from opentnsim.core.utils import time_to_numpy
from opentnsim.constants import gravitational_acceleration
from opentnsim.environment.mixins.hydrodynamics import HydrodynamicDataManager
from opentnsim.graph.calculations import transform_geometry
from opentnsim.graph.utils import (
    get_sailing_information_on_edge_to_distance_on_another_edge,
    get_sailing_time,
    get_geometry_of_edge,
    node_path_to_edge_path,
)
from opentnsim.lock.logutils import get_vessels_per_cycle, get_levelling_cycles
from opentnsim.lock.utils import (
    _check_if_vessel_is_last_vessel,
    _get_previous_operations,
    _get_operation_info,
    _get_vessels_that_passed_the_lock_chamber,
    _check_if_vessel_is_first_vessel,
    _get_vessel_sailing_in_speed,
    _get_vessel_sailing_out_speed,
    _get_vessel_sailing_speed_in_lock,
    _get_vessel_sailing_speed_out_lock,
    _get_distance_to_lock,
    _get_vessels_from_planned_operation,
    _get_first_vessel_of_lock_operation,
    _get_last_vessel_of_lock_operation,
    _get_edge_route_to_lock,
    _get_edge_route_to_waiting_area,
    _get_water_levels_before_and_after_levelling,
    _get_information_for_lock_operation,
    _update_lock_vessel_planning,
    _update_lock_operation_planning,
    _get_lock_operation_to_and_from_node,
    _correct_lock_operation_start_time_if_outside_of_operational_hours,
    _update_future_lock_operations_by_lock_delay_previous_operation,
    _get_last_vessel_planning_index,
)

def calculate_z(
    lock_chamber,
    t,
    t_start,
    direction,
    wlev_init,
    operation_index,
    operation_planning,
    start_node,
    end_node,
    node_open,
):
    # set default time and water level difference series
    z = np.zeros_like(t)

    # convert given t_start into np.datetime64 (this is required to communicate with the hydrodynamic data via the NetCDF package)
    t_start = time_to_numpy(t_start)

    hydromanager = HydrodynamicDataManager()
    
    # determine the actual water levels
    H_A_init = hydromanager._get_interpolated_hydrodynamic_series(t_start, start_node, "Water level")[0]
    H_B_init = hydromanager._get_interpolated_hydrodynamic_series(t_start, end_node, "Water level")[0]
    if wlev_init is None:
        operation_planning_lock = operation_planning[operation_planning.lock_chamber == lock_chamber.name]
        last_operations = operation_planning_lock[operation_planning_lock.operation_index < operation_index]
        if not last_operations.empty:
            last_operation = last_operations.iloc[-1]
            last_operation_direction = last_operation.direction
            last_operation_stop = last_operation.time_lock_operation_stop + pd.Timedelta(seconds = lock_chamber.gate_closing_time)
            if not last_operation_direction:
                wlev_init = H_B_init
                if lock_chamber.closing_gate_in_between_operations and last_operation_stop <= t_start:
                    wlev_init = hydromanager._get_interpolated_hydrodynamic_series(last_operation_stop, end_node, "Water level")[0]
            else:
                wlev_init = H_A_init
                if lock_chamber.closing_gate_in_between_operations and last_operation_stop <= t_start:
                    wlev_init = hydromanager._get_interpolated_hydrodynamic_series(last_operation_stop, start_node, "Water level")[0]
        elif node_open == start_node:
            wlev_init = H_A_init
        else:
            wlev_init = H_B_init

    if not direction:
        z[0:] = H_B_init - wlev_init
    else:
        z[0:] = H_A_init - wlev_init

    return z, wlev_init


def levelling_time_equation(
    t,
    z,
    lock_length,
    lock_width,
    disch_coeff,
    gate_opening_time,
    opening_area,
    t_start,
    dt,
    direction,
    water_level_difference_limit_to_open_gate,
    lock_start_node,
    lock_end_node,
    wlev_init,
    H_A = None,
    H_B = None,
    time_gate_to_be_open = pd.Timestamp('NaT'),
):
    """Calculates the levelling time of a lock operation based on Eq. 4.64 of Ports and Waterways Open Textbook (https://books.open.tudelft.nl/home/catalog/book/204)
    This function is called by get_levelling_time()
    Returns
    -------
    levelling_time : float
        the time duration of the levelling process
    t : list of float
        the time series of the levelling process
    z : list of float
        the water level difference series over the time of the levelling process
    """
    dt = t[1]-t[0]
    t_start = time_to_numpy(t_start)
    A_ch = lock_length * lock_width  # surface area of the lock chamber [m^2] (constant over time)
    m = disch_coeff  # discharge coefficient [-] (constant over time)
    g = gravitational_acceleration  # gravitational acceleration [m/(s^2)] (constant over time)
    T1 = gate_opening_time  # time to open the gate [s] (constant over time)
    A_s = np.linspace(0, opening_area, int(T1 / float(dt)))  # sluice opening area over time when opening [m^2] (time-dependent)
    A_s = np.append(A_s, [opening_area] * (len(z) - len(A_s)))  # sluice opening over full levelling process [m^2] (time-dependent)
    hydromanager = HydrodynamicDataManager()
    interp_times = [t_start + pd.Timedelta(seconds=dt) for dt in t]
    if H_A is None:
        H_A = hydromanager._get_interpolated_hydrodynamic_series(interp_times,lock_start_node,'Water level')
    else:
        H_A = H_A*np.ones(len(interp_times))
    if H_B is None:
        H_B = hydromanager._get_interpolated_hydrodynamic_series(interp_times,lock_end_node,'Water level')
    else:
        H_B = H_B*np.ones(len(interp_times))
    H_A_init = H_A[0]
    H_B_init = H_B[0]
    duration_until_gate_has_to_be_open = time_gate_to_be_open - t_start
    t_index_gate_has_to_be_open = None
    if not pd.isna(duration_until_gate_has_to_be_open):
        t_index_gate_has_to_be_open = int(duration_until_gate_has_to_be_open.total_seconds()/dt)

    if not direction:
        factor = 1
        if wlev_init > H_B_init:
            factor = -1
    else:
        factor = 1
        if wlev_init > H_A_init:
            factor = -1

    # time-integration by (sefl-coded) Euler's method TODO Checken of we een standaard solver kunnen gebruiken. En of we dit algoritme los kunnen maken van de klasse.
    z = abs(z)
    
    for i in range(len(t) - 1):
        deltaH_A = H_A[i + 1] - H_A[i]  # water level difference at side A between time = i and time = i + 1
        deltaH_B = H_B[i + 1] - H_B[i]  # water level difference at side B between time = i and time = i + 1
        
        # determine the contribution to the change in water level difference outside of the lock (i.e., due to tides) in the water level difference at time = i + 1
        if not direction:
            to_wlev_change = deltaH_B*factor
        else:
            to_wlev_change = deltaH_A*factor

        dz_dt = -m * A_s[i] * np.sqrt(2 * g * np.max([0, z[i]])) / A_ch  # change in water level difference over time [m/s]
        dz = dz_dt * float(dt)

        # calculate the new water level difference at time = i + 1
        z[i + 1] = z[i] + dz + to_wlev_change
        
        # prevents overshooting of the water level difference
        if np.sign(z[i + 1]) != np.sign(z[i]):  
            z[i + 1] = 0

        # continue levelling if the water level difference is greater than a default 5 cm (the last 5 cm of water level difference takes long to overcome, so lock master opens gate)
        if np.abs(z[i + 1]) > water_level_difference_limit_to_open_gate:
            continue

        # breaks levelling if one of the conditions is met
        if t_index_gate_has_to_be_open is None:
            z[(i + 1) :] = np.nan  # set all next values of the water level series to nan
            break
        elif i >= t_index_gate_has_to_be_open:
            z[(i + 1) :] = np.nan
            break

    # determining levelling time based on the first nan of the series TODO: Class-functie maken _get_levelling_time()
    if len(np.argwhere(np.isnan(z))):
        levelling_time = t[np.argwhere(np.isnan(z))[0]][0]
    else:
        levelling_time = t[-1]

    z = factor*z
    return levelling_time, t, z


def calculate_levelling_time(lock_chamber, 
                             t_start, 
                             direction, 
                             wlev_init=None, 
                             operation_index=0, 
                             H_A = None,
                             H_B = None,
                             prediction=False,
                             time_gate_to_be_open = pd.Timestamp('NaT')):
    """
    Calculates the levelling time of a lock operation

    Parameters
    ----------
    t_start :
        the start time of the levelling process
    direction : int
        the direction of the vessel: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)
    wlev_init : float
        initial water level in the lock chamber
    same_direction : bool
        states if the levelling process is predicted in the same direction as the last lock operation (True) or not (False)
    prediction : bool
        states if the levelling process is only predicted (True) or executed (False)

    Returns
    -------
    levelling_time : float
        the time duration of the levelling process
    t : list of float
        the time series of the levelling process
    z : list of float
        the water level difference series over the time of the levelling process
    """
    # TODO: functie maken om tstart om te zetten (met _to_array)
    # TODO: Bij andere klasses altijd checken of iets een datetime.datetime is. En als dit niet zo is een error inbouwen of hem gelijk omzetten.
    dt = lock_chamber.time_step
    t_final = 3600  # maximum levelling time has been set to an hour
    t = np.arange(0, t_final + float(dt), float(dt))
    t_start = time_to_numpy(t_start)
    # if there is no hydrodynamic data included in the run, use the constant levelling time included in the lock object
    if not hasattr(lock_chamber.env,'hydrodynamics'):
        levelling_time = lock_chamber.levelling_time
        z = np.zeros(len(t))
        return levelling_time, t, z

    node_open=lock_chamber.gate_open_at_node,
    if prediction:
        node_open = lock_chamber.start_node
        if direction:
            node_open = lock_chamber.end_node

    if H_A is None or H_B is None:
        z, wlev_init = calculate_z(
            lock_chamber,
            t=t,
            t_start=t_start,
            direction=direction,
            wlev_init=wlev_init,
            operation_index=operation_index,
            operation_planning=lock_chamber.lock_complex.operation_planning,
            start_node=lock_chamber.start_node,
            end_node=lock_chamber.end_node,
            node_open=node_open,
        )
    else:
        wlev_init = np.abs(H_B - H_A)
        z = wlev_init*np.ones(len(t))

    # if a function has been included to predict the levelling time based on the water level difference: calculate the levelling time based on the initial water level difference
    if callable(lock_chamber.levelling_time):
        levelling_time = lock_chamber.levelling_time(z[0])
        return levelling_time, t, z

    # if no function has been included: compute the levelling time based on Eq. 4.64 of Ports and Waterways Open Textbook (https://books.open.tudelft.nl/home/catalog/book/204)
    hydromanager = HydrodynamicDataManager()
    levelling_time, t, z = levelling_time_equation(
        t=t,
        z=z,
        lock_length=lock_chamber.lock_length,
        lock_width=lock_chamber.lock_width,
        disch_coeff=lock_chamber.disch_coeff,
        gate_opening_time=lock_chamber.gate_opening_time,
        opening_area=lock_chamber.opening_area,
        t_start=t_start,
        dt=dt,
        direction=direction,
        water_level_difference_limit_to_open_gate=lock_chamber.water_level_difference_limit_to_open_gate,
        lock_start_node=lock_chamber.start_node,
        lock_end_node=lock_chamber.end_node,
        wlev_init=wlev_init,
        time_gate_to_be_open = time_gate_to_be_open,
        H_A = H_A,
        H_B = H_B,
    )

    # if this function was not ran as a prediction, but rather as the actual levelling event: update the water level time series of the lock chamber
    time_series = lock_chamber.time
    t_start = t_start.astype('datetime64[s]')
    t_index_lock = np.abs(time_series - t_start).argmin()

    if not prediction:
        hydromanager = HydrodynamicDataManager()
        node = lock_chamber.edge[0]
        if not direction:
            node = lock_chamber.edge[1]
        for z_index, dt in enumerate(t):
            if pd.isna(z[z_index]):
                break
            wlev_harbour = hydromanager._get_hydrodynamic_data_value(t_start + np.timedelta64(int(dt),'s'), node, 'Water level')
            lock_chamber.water_level[t_index_lock + z_index + 1] = wlev_harbour - z[z_index]

        t_final = t_start + np.timedelta64(int(levelling_time),'s')
        t_index_final_lock = np.abs(time_series - t_final).argmin()
        interp_time = time_series[t_index_final_lock:]
        H_A = hydromanager.hydrodynamic_data['Water level'].sel({'STATION':lock_chamber.start_node}).values
        H_B = hydromanager.hydrodynamic_data['Water level'].sel({'STATION':lock_chamber.end_node}).values
        H_time = hydromanager.hydrodynamic_data['TIME'].values.astype('datetime64[ns]').astype('int64')

        if not direction:
            lock_chamber.water_level[t_index_final_lock:] = np.interp(
                interp_time.astype('datetime64[ns]').astype('int64'),
                H_time,
                H_B)
        else:
            lock_chamber.water_level[t_index_final_lock:] = np.interp(
                interp_time.astype('datetime64[ns]').astype('int64'),
                H_time,
                H_A)

    return levelling_time, t, z


def calculate_lock_operation_start_information(lock_chamber, vessel, operation_index, direction):
    # determine the time that the lock operation can start (operation perspective)
    time_lock_operation_start = calculate_vessel_passing_start_time(lock_chamber, vessel, operation_index, direction)

    # correct the start time of the lock operation if it will fall outside of the operation hours of the lock complex
    time_lock_operation_start = _correct_lock_operation_start_time_if_outside_of_operational_hours(lock_chamber, time_lock_operation_start)

    # determine the time that vessel can start entering the lock
    time_lock_entry_start = calculate_lock_entry_start_time(lock_chamber, vessel, operation_index, direction, time_lock_operation_start)

    # determine the minimum time that gate should be opened in advance of a vessel arrival and add this to the vessel planning
    minimum_advance_to_open_gate = pd.Timedelta(seconds=0)
    if vessel is not None:
        minimum_advance_to_open_gate = lock_chamber.minimum_advance_to_open_gate
        
    time_potential_lock_gate_opening_stop = time_lock_entry_start - minimum_advance_to_open_gate
    previous_planned_operations = _get_previous_operations(lock_chamber, operation_index)
    if not previous_planned_operations.empty:
        previous_operation = previous_planned_operations.iloc[-1]
        if len(previous_operation.vessels):
            time_potential_lock_gate_opening_stop = time_lock_operation_start
        if time_potential_lock_gate_opening_stop < previous_operation.time_lock_operation_stop:
            previous_operation_stop = previous_operation.time_lock_operation_stop
            operation_delay = previous_operation_stop - time_potential_lock_gate_opening_stop
            time_lock_operation_start += operation_delay
            time_lock_entry_start += operation_delay
            time_potential_lock_gate_opening_stop += operation_delay

    # determine the lock entry stop and gate opening stop time
    time_lock_entry_stop = calculate_lock_entry_stop_time(lock_chamber, vessel, operation_index, direction, time_lock_operation_start)

    # determine the delay time for the vessel to enter the lock
    delay = pd.Timedelta(seconds=0)
    if vessel is not None:
        delay = calculate_sailing_in_time_delay(lock_chamber, vessel, operation_index, time_lock_entry_start)

    arrival_information = {"time_potential_lock_gate_opening_stop": time_potential_lock_gate_opening_stop + delay,
                           "time_lock_operation_start": time_lock_operation_start + delay,
                           "time_lock_entry_start": time_lock_entry_start + delay,
                           "time_lock_entry_stop": time_lock_entry_stop + delay}

    return arrival_information


def calculate_lock_departure_information(lock_chamber, vessel, operation_index, direction, levelling_information):
    is_last_vessel = _check_if_vessel_is_last_vessel(lock_chamber, vessel, operation_index)
    time_lock_departure_start = calculate_vessel_departure_start_time(lock_chamber, vessel, operation_index, direction, levelling_information["time_gate_opening_stop"])

    correction = None
    if is_last_vessel:
        correction = time_lock_departure_start
    time_lock_departure_stop = calculate_vessel_departure_stop_time(lock_chamber, vessel, operation_index, direction, levelling_information["time_gate_opening_stop"], correction)

    if is_last_vessel:
        time_lock_operation_stop = calculate_lock_operation_stop_time(lock_chamber, vessel, operation_index, direction, levelling_information["time_gate_opening_stop"])
        time_lock_gate_closing_start = calculate_lock_gate_closing_time(lock_chamber, vessel, operation_index, direction, levelling_information["time_gate_opening_stop"])
    else:
        time_lock_operation_stop = time_lock_departure_stop
        time_lock_gate_closing_start = time_lock_departure_stop

    departure_information = {"time_lock_departure_start":time_lock_departure_start,
                             "time_lock_departure_stop":time_lock_departure_stop,
                             "time_lock_operation_stop":time_lock_operation_stop,
                             "time_lock_gate_closing_start":time_lock_gate_closing_start,
                             "time_potential_lock_gate_closure_start": time_lock_gate_closing_start,}
    return departure_information


def calculate_sailing_information_on_route_to_lock_complex(lock_complex, vessel, lock_end_node):
    """
    Calculates the sailing information (i.e., duration, distance, and speed) of the vessel per edge of its route between its current location and the lock gate

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    lock_end_node : str
        the node name that forms the end node of the lock complex given the direction of the vessel

    Returns
    -------
    sailing_time : pd.DataFrame
        sailing information (i.e., duration, distance, and speed) per edge of the route of the vessel between its current location and the lock gate
    """

    # unpacks the logbook of the vessel
    vessel_df = pd.DataFrame(vessel.logbook)
    if vessel_df.empty:
        return pd.DataFrame()

    # determine the sailing time already based on the current edge (if registration node is not coupled to node, but instead is somewhere along the edge: not sure if this is already implemented)
    current_time = pd.Timestamp(datetime.datetime.fromtimestamp(vessel.env.now))
    reversed_vessel_df = vessel_df.iloc[::-1]
    for _, message in reversed_vessel_df.iterrows():
        if 'node' in message.Message:
            break
    passed_time = (current_time - message.Timestamp).total_seconds()

    # determines the distance from the node of the edge to the lock gate (depending on the direction of the vessel)
    distance = lock_complex.distance_from_start_node_to_lock_gate_A
    if lock_end_node != lock_complex.end_node:
        distance = lock_complex.distance_from_end_node_to_lock_gate_B

    # determine the sailing time from its current node to the end of the lock complex (depending on the direction of the vessel)
    route_vessel = vessel.route_ahead
    edge_route_vessel = vessel.edge_route_ahead
    edge_route_index_current_node = route_vessel.index(vessel.current_node)
    edge_route_index_end_of_lock_complex = route_vessel.index(lock_end_node)
    edge_route_vessel_to_pass_lock_complex = edge_route_vessel[edge_route_index_current_node:edge_route_index_end_of_lock_complex]
    _, sailing_information = get_sailing_time(vessel, edge_route_vessel_to_pass_lock_complex) #TODO: maybe rename this function in the VTS, because it provides a dataframe of the sailing information (i.e., time, speed, and distance) per edge over the route of the vessel

    # correct the sailing time at the lock complex edge to the distance on that edge from the node to the lock gate (depending on the direction of the vessel)
    last_sailing_index = sailing_information.iloc[-1].index
    sailing_information.loc[last_sailing_index, 'distance'] = distance
    sailing_information.loc[last_sailing_index, 'time'] = distance / sailing_information.loc[last_sailing_index, 'speed']

    # if there are overruled speeds implemented, correct the above speeds and sailing times
    if not vessel.overruled_speed.empty:
        for edge, overruled_speed in vessel.overruled_speed.iterrows():
            edge_index_mask = sailing_information.index == edge
            sailing_information.loc[edge_index_mask, 'speed'] = overruled_speed.speed
            sailing_information.loc[edge_index_mask, 'time'] = sailing_information.loc[edge_index_mask, 'distance'] / sailing_information.loc[edge_index_mask, 'speed']

    # determine the index of the first edge in the sailing time dataframe to correct the sailing distance and sailing time of this edge with the already passed time and passed distance by this ship over this edge
    index_sailing_on_first_edge = (sailing_information[sailing_information.index.isin([(vessel.current_node, edge_route_vessel_to_pass_lock_complex[0][1], 0)])].iloc[0].name)
    index_mask = sailing_information.index == index_sailing_on_first_edge
    interpolation = 1 - passed_time / sailing_information.loc[index_mask].Time
    sailing_information.loc[sailing_information[index_mask].index, 'distance'] = sailing_information.loc[sailing_information[index_mask].index, 'distance'] * interpolation
    sailing_information.loc[sailing_information[index_mask].index, 'time'] = sailing_information.loc[sailing_information[index_mask].index, 'time'] * interpolation
    sailing_information['speed'] = sailing_information['speed'].astype(float)

    return sailing_information


def calculate_sailing_time_to_waiting_area(waiting_area, vessel):
    """TODO: note that this function looks a lot like other 'calculate_sailing_time_to'-functions below, so maybe we can investigate to combine the functions
    Calculates the sailing time of a vessel from its location to the waiting area

    Parameters
    -------------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput

    Returns
    -------
    sailing_to_waiting_area_time: pd.Timedelta
        sailing time to the waiting area in [s]
    sailing_distance: float
        sailing distance to the waiting area in [m]
    average_sailing_speed: float
        average sailing speed to the lock chambers's waiting area in [m/s]

    """
    if vessel is None:
        return pd.Timedelta(seconds=0.), np.nan, np.nan

    # determine route to the start node of the edge at which the waiting area is located
    edge_route_to_waiting_area = _get_edge_route_to_waiting_area(vessel, waiting_area, last_node_included = True)
    # determine the distance that the vessel has to sail on the edge at which the waiting area is located (from the start node of the edge)
    distance_to_waiting_area_on_last_edge = waiting_area.distance_from_edge_start

    # calculation of the sailing information (time, distance, speed) per edge on route to the waiting area
    sailing_to_waiting_area = get_sailing_information_on_edge_to_distance_on_another_edge(
        vessel, edge_route_to_waiting_area, 0., distance_to_waiting_area_on_last_edge, False)

    # calculation of the sailing time, distance, and average speed to the waiting area
    sailing_to_waiting_area_time = sailing_to_waiting_area[0]
    sailing_distance = sailing_to_waiting_area[1]
    # a vessel that does not have to sail (e.g. it is at the waiting area already) has no sailing time and no speed. Check this
    # explicitly: a division by 0 only raises an error for Python floats, a numpy distance would give an infinite speed.
    sailing_seconds = sailing_to_waiting_area_time.total_seconds()
    if sailing_seconds:
        average_sailing_speed = sailing_distance / sailing_seconds
    else:
        average_sailing_speed = 0.

    return sailing_to_waiting_area_time, sailing_distance, average_sailing_speed


def calculate_sailing_time_to_lineup_area(lineup_area, vessel):
    """
    Calculates the sailing time of a vessel from its location to the line-up area

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput

    Returns
    -------
    sailing_to_lineup_area_time : pd.Timedelta
        sailing time to the lock chambers's line-up area in [s]

    """
    if vessel is None:
        return pd.Timedelta(seconds = 0.)

    current_node = vessel.current_node
    # unpack first encountered line-up area
    if lineup_area is None:
        return pd.Timedelta('NaT')

    # determine the route of the vessel to the line-up area edge
    route_to_lineup_area = nx.dijkstra_path(lineup_area.env.graph, current_node, lineup_area.end_node)

    # determine the distance that the vessel has to sail on the edge at which the line-up area is located (from the start node of the edge)
    distance_to_lineup_area_from_last_node = lineup_area.distance_from_start_edge

    # calculation of the sailing information (time, distance, speed) per edge on route to the line-up area
    sailing_to_lineup_area_time = get_sailing_information_on_edge_to_distance_on_another_edge(vessel, route_to_lineup_area, 0., distance_to_lineup_area_from_last_node, False)[0]

    return sailing_to_lineup_area_time

def calculate_sailing_time_to_approach_point_and_lock_gate(lock_chamber, vessel, direction, distance_sailed=0.):
    """
    Calculates the sailing time of a vessel from its location to the approach point

    The approach point is the closest location in front of the lock gate where the outdirection vessel(s) can pass the indirection vessel waiting to enter the lock.
    The point is located in between the line-up area and the lock gate.

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    direction : int
        the direction of the vessel: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)
    current_node : str
        the node name (which has to be in the graph) at which the vessel is currently sailing

    Returns
    -------
    sailing_to_lineup_area_time : pd.Timedelta
        sailing time to the lock chambers's line-up area in [s]

    """
    if vessel is None:
        return pd.Timedelta(seconds=0)

    # unpack sailing distance from crossing point to lock gate
    sailing_distance_from_entry = lock_chamber.sailing_distance_to_crossing_point_A
    if direction:
        sailing_distance_from_entry = lock_chamber.sailing_distance_to_crossing_point_B

    # determine the time of entering the lock
    sailing_speed_during_entry = _get_vessel_sailing_in_speed(lock_chamber, vessel, direction)
    sailing_time_entry = pd.Timedelta(seconds=sailing_distance_from_entry / sailing_speed_during_entry)

    # determine the time of the vessel to its first encountered waiting area and lock_gate
    sailing_time_to_lock_gate = calculate_sailing_time_to_lock_gate(lock_chamber, vessel, direction, distance_sailed)
    
    # determine the sailing time to the approach point
    sailing_time_to_start_approach = sailing_time_to_lock_gate - sailing_time_entry
    return sailing_time_to_start_approach, sailing_time_to_lock_gate

def calculate_delay_until_arrival_within_operational_hours(lock_complex, time_sailing_to_lock_start):
    operational_hours = lock_complex.operational_hours
    within_operation_hours = operational_hours[(time_sailing_to_lock_start >= operational_hours.start_time) &
                                               (time_sailing_to_lock_start <= operational_hours.stop_time)]
    delay = pd.Timedelta(seconds=0)
    if within_operation_hours.empty:
        first_available_hour = operational_hours[operational_hours.start_time >= time_sailing_to_lock_start].iloc[0]
        delay = first_available_hour.start_time - time_sailing_to_lock_start
    return delay


def calculate_sailing_time_to_lock_gate(lock_chamber, vessel, direction, distance_sailed=0.):
    """
    Calculates the sailing time of a vessel from its location to the first lock gate that it will encounter

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    direction : int
        the direction of the vessel: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)

    Returns
    -------
    sailing_to_lineup_area_time : pd.Timedelta
        sailing time to the lock chambers's line-up area in [s]

    """
    if vessel is None:
        return pd.Timedelta(seconds=0.)
    graph = vessel.env.graph

    # determine the end node of the lock complex from the perspective of the vessel and the distance from the start node of the lock complex to the lock gate
    distance_to_lock = _get_distance_to_lock(lock_chamber, direction) - distance_sailed

    # determine the route of the vessel to the end node of the lock complex from the perspective of the vessel
    lock_edge = (lock_chamber.edge[1], lock_chamber.edge[0]) + lock_chamber.edge[2:] 
    if direction:
        lock_edge = lock_chamber.edge
    route_to_lock_chamber = nx.shortest_path(graph, vessel.current_node, lock_edge[0])
    edge_route_to_lock_chamber = node_path_to_edge_path(graph, route_to_lock_chamber)

    # calculate sailing time to the start node of the edge of lock complex from the perspective of the vessel
    sailing_to_lock_chamber_time, sailing_to_lock_chamber_distance = get_sailing_information_on_edge_to_distance_on_another_edge(
        vessel, edge_route_to_lock_chamber, return_dataframe=False)
    sailing_to_lock_chamber_time = sailing_to_lock_chamber_time.total_seconds()

    # add sailing distance and time to the lock gate on the edge of the lock complex to sailing information to the start node of this edge
    sailing_to_lock_chamber_distance += distance_to_lock
    sailing_to_lock_chamber_time += distance_to_lock / _get_vessel_sailing_in_speed(lock_chamber, vessel, direction)
    sailing_to_lock_chamber_time = pd.Timedelta(seconds=sailing_to_lock_chamber_time)
    return sailing_to_lock_chamber_time


def calculate_sailing_time_to_pass_lock(lock_chamber, vessel):
    if vessel is None:
        return pd.Timedelta(seconds=0.)

    edge_route_to_lock_chamber = _get_edge_route_to_lock(vessel, lock_chamber, True)

    # calculate sailing time to the start node of the edge of lock complex from the perspective of the vessel
    _, sailing_to_lock_chamber = get_sailing_time(vessel, edge_route_to_lock_chamber)
    sailing_to_lock_chamber_time = sailing_to_lock_chamber['time'].sum()

    return pd.Timedelta(seconds=sailing_to_lock_chamber_time)


def calculate_sailing_time_in_lock(lock_chamber, vessel, operation_index, direction):
    """
    Calculates the time duration that a vessel needs to enter the lock until laying still

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    operation_index : int
        index of the lock operation
    direction : int
        the direction of the lock operation: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)

    Returns
    -------
    sailing_time_into_lock : pd.Timedelta
        the time duration of the process of sail in the lock [s]

    """
    # determine the vessels assigned to the lock operation (that are already in the lock)
    vessels = _get_vessels_from_planned_operation(lock_chamber, operation_index=operation_index)

    # determine the sailing distance from the lock gate to the position assigned to the vessel
    vessel_index = vessels.index(vessel)
    sailing_distance_from_lock_gate = (lock_chamber.lock_length - np.sum([vessel.L for vessel in vessels[:vessel_index]])) - 0.5 * vessel.L

    # determine the sailing speed of the vessel in the lock
    sailing_speed_into_lock = _get_vessel_sailing_speed_in_lock(lock_chamber, vessel, direction)

    # calculate the time required to complete the process of sailing from the lock gate to laying still in the lock chamber on the assigned longitudinal coordinate (x)
    sailing_time_into_lock = pd.Timedelta(seconds=sailing_distance_from_lock_gate / sailing_speed_into_lock)

    return sailing_time_into_lock



def calculate_sailing_in_time_delay(
    lock_chamber,
    vessel,
    operation_index,
    time_lock_entry_start=None,
):
    """
    Calculates the minimum required time gap between two entering vessels.
    """

    if vessel is None:
        return pd.Timedelta(0)

    vessels = _get_vessels_from_planned_operation(
        lock_chamber,
        operation_index=operation_index,
    )

    vessel_index = vessels.index(vessel)

    if vessel_index == 0:
        return pd.Timedelta(0)

    vessel_planning = lock_chamber.lock_complex.vessel_planning

    # Get vessel IDs up to and including the current vessel.
    vessel_ids = [v.id for v in vessels[:vessel_index + 1]]

    # Extract the ID and entry-time arrays.
    planning_ids = vessel_planning["id"].to_numpy()
    entry_time_data = vessel_planning[
        "time_lock_entry_start"
    ].to_numpy(copy=False)

    # Build a mapping that also handles duplicate vessel IDs.
    positions_by_id = {}

    for position, vessel_id in enumerate(planning_ids):
        positions_by_id.setdefault(vessel_id, []).append(position)

    # Preserve the same row-selection behaviour as set_index().loc.
    vessel_rows = [
        position
        for vessel_id in vessel_ids
        for position in positions_by_id[vessel_id]
    ]

    entry_times = entry_time_data[vessel_rows].copy()

    # Override the current vessel's entry time if provided.
    if time_lock_entry_start is not None:
        entry_times[-1] = time_lock_entry_start

    gap_required = lock_chamber.sailing_in_time_gap_through_gate

    # Calculate consecutive time differences.
    gaps = np.diff(entry_times)

    # Sum only the required delays.
    delays = np.maximum(
        pd.Timedelta(0),
        gap_required - gaps,
    )

    return pd.Timedelta(delays.sum())



def calculate_vessel_entry_duration(lock_chamber, vessel, direction):
    """
    Calculates the time duration required for a vessel starts entering the lock (from approach point to first encountered lock gate)

    Parameters
    ----------
    vessel : type [optional]
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    direction : int
        the direction of the vessel: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)

    Returns
    -------
    sailing_time_entry : pd.Timedelta
        the time duration required for a vessel starts entering the lock [s]

    """
    # determine the distance from the lock gate to the approach point
    if vessel is None:
        return pd.Timedelta(seconds=0.)

    sailing_distance_from_entry = lock_chamber.sailing_distance_to_crossing_point_A
    if direction:
        sailing_distance_from_entry = lock_chamber.sailing_distance_to_crossing_point_B

    # determine the vessel speed when entering the lock
    sailing_speed_during_entry = _get_vessel_sailing_in_speed(lock_chamber, vessel, direction)

    # determine the time of the process of entering
    sailing_time_entry = pd.Timedelta(seconds=sailing_distance_from_entry / sailing_speed_during_entry)

    return sailing_time_entry


def calculate_vessel_passing_start_time(lock_chamber, vessel, operation_index, direction):
    """
    Calculates the start time that a vessel can start its manoeuvre of entering the lock

    Parameters
    ----------
    vessel : type [optional]
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    operation_index : int
        the index of the lock operation in the operation planning of the lock complex master
    direction : int
        the direction of the vessel: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)

    Returns
    -------
    vessel_passing_start_timestamp : pd.Timestamp
        the moment in time that a vessel starts entering the lock from the approach point

    """
    # determines the current time
    current_time = pd.Timestamp(datetime.datetime.fromtimestamp(lock_chamber.env.now))

    # calculate the sailing time durations to the lock gate, the approach point and if there is any form of delay for this
    sailing_time_to_lock = calculate_sailing_time_to_lock_gate(lock_chamber, vessel, direction)
    sailing_time_entry = calculate_vessel_entry_duration(lock_chamber, vessel, direction)
    sailing_in_delay = calculate_sailing_in_time_delay(lock_chamber, vessel, operation_index)

    # calculate time that the vessel can start passing the lock
    vessel_passing_start_timestamp = current_time + (sailing_time_to_lock - sailing_time_entry) + sailing_in_delay

    return vessel_passing_start_timestamp


def calculate_lock_operation_start_time(lock_chamber, vessel, operation_index, direction):
    """
    Calculates the new earliest possible start time of a lock operation

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    operation_index : int
        the index of the lock operation in the operation planning of the lock complex master
    direction : int
        the direction of the vessel: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)

    Returns
    -------
    lock_operation_start_time : pd.Timestamp
        the moment in time of the start of the lock operation

    """
    # determines the lock operation start time based on the first vessel that was assigned to this lock operation
    first_vessel = _get_first_vessel_of_lock_operation(lock_chamber, vessel, operation_index)
    lock_operation_start_time = calculate_vessel_passing_start_time(lock_chamber, first_vessel, operation_index, direction)
    
    # determines the lock_operation_start_time based on whether it fits given the previous lock operations (should not be overlapping)
    previous_operations = _get_previous_operations(lock_chamber, operation_index)
    if not previous_operations.empty:
        previous_operation = previous_operations.iloc[-1]
        previous_lock_operation_stop_time = previous_operation.time_lock_operation_stop
        if lock_operation_start_time < previous_lock_operation_stop_time:
            lock_operation_start_time = previous_lock_operation_stop_time

    return lock_operation_start_time


def calculate_lock_gate_opening_time(lock_chamber, vessel, operation_index, direction, operation_start_time):
    """
    Calculates the time at which the lock gate can open before an vessel arrival

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    operation_index : int
        the index of the lock operation in the operation planning of the lock complex master
    direction : int
        the direction of the vessel: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)

    Returns
    -------
    lock_entry_start_time : pd.Timestamp
        the time at which the lock gate can open before an vessel arrival
    """
    first_vessel = _get_first_vessel_of_lock_operation(lock_chamber, vessel, operation_index)
    lock_entry_start_duration = calculate_vessel_entry_duration(lock_chamber, first_vessel, direction)
    lock_entry_start_duration -= lock_chamber.minimum_advance_to_open_gate
    lock_entry_start_time = lock_entry_start_duration + operation_start_time
    return lock_entry_start_time


def calculate_lock_entry_start_time(lock_chamber, vessel, operation_index, direction, operation_start_time):
    """
    Calculates the time at which the vessel can start sailing into to lock

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    operation_index : int
        the index of the lock operation in the operation planning of the lock complex master
    direction : int
        the direction of the vessel: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)

    Returns
    -------
    lock_entry_start_time : pd.Timestamp
        the time at which the vessel can start sailing into to lock
    """
    first_vessel = _get_first_vessel_of_lock_operation(lock_chamber, vessel, operation_index)
    lock_entry_start_duration = calculate_vessel_entry_duration(lock_chamber, first_vessel, direction)
    lock_entry_start_time = lock_entry_start_duration + operation_start_time
    return lock_entry_start_time


def calculate_vessel_entry_stop_time(lock_chamber, vessel, operation_index, direction):
    """
    Calculates the moment in time that a vessel finished its lock entry process

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    operation_index : int
        index of the lock operation
    direction : int
        the direction of the lock operation: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)

    Returns
    -------
    vessel_entry_stop_time : pd.Timestamp
         the moment in time that the vessel stops entering the lock
    """

    # determine the moment in time that the vessel starts to enter the lock
    vessel_entry_start_time = calculate_vessel_entry_duration(lock_chamber, vessel, direction)

    # determine the time duration of the vessel in the lock
    sailing_time_in_lock = calculate_sailing_time_in_lock(lock_chamber, vessel, operation_index, direction)

    # calculate the moment in time that the vessel stops entering the lock
    vessel_entry_stop_time = vessel_entry_start_time + sailing_time_in_lock

    return vessel_entry_stop_time


def calculate_lock_entry_stop_time(lock_chamber, vessel, operation_index, direction, lock_entry_start_time):
    """
    Calculates the moment in time that a lock operation entry process of a lock operation is finished (all vessels are in lock chamber)

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    operation_index : int
        index of the lock operation
    direction : int
        the direction of the lock operation: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)

    Returns
    -------
    lock_entry_stop_time : pd.Timestamp
        the time that a lock operation entry process is finished
    """

    # determine the last assigned vessel of the lock operation to determine the lock entry stop time
    if vessel is None:
        return lock_entry_start_time
    last_vessel = _get_last_vessel_of_lock_operation(lock_chamber, vessel, operation_index)
    lock_entry_stop_duration = calculate_vessel_entry_stop_time(lock_chamber, last_vessel, operation_index, direction)
    lock_entry_stop_time = lock_entry_stop_duration + lock_entry_start_time
    return lock_entry_stop_time


def calculate_lock_operation_times(
        lock_chamber, operation_index, start_time, vessel = None, direction=None, wlev_init = None, new_operation = False):
    """
    Calculates the moments in time of the start and stop of the operation steps of the lock: (1) gate closing, (2) levelling, (3) gate opening

    Parameters
    ----------
    operation_index : int
        the index of the lock operation in the operation planning of the lock complex master
    last_entering_time : pd.Timestamp
        the time that the last vessel entered the lock
    start_time : pd.Timestamp
        the start time of the lock operation (i.e., for the gate to close)
    vessel : type [optional]
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    direction : int [optional]
        the direction of the vessel: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)

    Returns
    -------
    levelling_information : dict
        including:
            time_gate_closing_start : pd.Timestamp
                the time that the lock gate are planned to start closing
            time_gate_closing_stop : pd.Timestamp
                the time that the lock gate are planned to stop closing
            time_levelling_start : pd.Timestamp
                the time that the lock chamber is planned to start levelling
            time_levelling_stop : pd.Timestamp
                the time that the lock chamber is planned to stop levelling
            time_gate_opening_start : pd.Timestamp
                the time that the lock gate are planned to start opening
            time_gate_opening_stop : pd.Timestamp
                the time that the lock gate are planned to stop opening
    """
    # unpack the lock complex master's vessel and operation plannings
    lock_complex = lock_chamber.lock_complex
    vessel_planning = lock_complex.vessel_planning
    operation_planning = lock_complex.operation_planning
    this_operation = _get_operation_info(lock_chamber, operation_index)
    operation_planning_index = this_operation.name
    operation_row = operation_planning.loc[operation_planning_index]
    # The vessel goes with the operation that is already planned if the gates of that operation have not started closing yet
    # at the start time of the vessel. Nothing is planned yet (time is NaT, NaN or None) if the operation has no vessels.
    planned_closing_start = operation_row["time_gate_closing_start"]
    planned = pd.notna(planned_closing_start)
    vessel_goes_with_previous_operation = planned and start_time < planned_closing_start

    if vessel_goes_with_previous_operation and not new_operation:
        time_gate_closing_start = operation_row["time_gate_closing_start"]
        time_gate_closing_stop = operation_row["time_gate_closing_stop"]
        time_levelling_start = operation_row["time_levelling_start"]
        time_levelling_stop = operation_row["time_levelling_stop"]
        time_gate_opening_start = operation_row["time_gate_opening_start"]
        time_gate_opening_stop = operation_row["time_gate_opening_stop"]

    else:
        # set default time gate closing start as start time
        time_gate_closing_start = start_time

        # determine the new closing stop times of the gate and the time that the levelling can hence start
        time_gate_closing_stop = time_gate_closing_start + pd.Timedelta(seconds=lock_chamber.gate_closing_time)
        time_levelling_start = time_gate_closing_stop

        # overwrite the time of levelling start if there is a rule that the gate can close before a vessel is laying still and there are vessels in the lock (the vessel always has to lay still before levelling can start)
        if lock_chamber.close_gate_before_vessel_is_laying_still and vessel is not None:
            vessel_planning_index = _get_last_vessel_planning_index(vessel_planning, vessel.id)
            vessel_row = vessel_planning.loc[vessel_planning_index]
            time_lock_entry_stop_vessel = vessel_row['time_lock_entry_stop']
            if not isinstance(time_lock_entry_stop_vessel,float):
                time_levelling_start = np.max([time_lock_entry_stop_vessel,time_levelling_start])
            else:
                time_levelling_start = time_levelling_start

        # determine levelling stop time and gate opening start and stop times
        time_levelling_stop,_,_ = calculate_levelling_time(
            lock_chamber, 
            t_start=time_levelling_start, 
            operation_index=operation_index,
            direction = direction, 
            wlev_init = wlev_init,
            prediction=True)

        time_levelling_stop = time_levelling_start + pd.Timedelta(seconds=time_levelling_stop)
        time_gate_opening_start = time_levelling_stop
        time_gate_opening_stop = time_levelling_stop + pd.Timedelta(seconds=lock_chamber.gate_opening_time)

    wlev_A, wlev_B = _get_water_levels_before_and_after_levelling(lock_chamber, time_levelling_start, time_levelling_stop, direction)

    levelling_information = {"time_gate_closing_start":time_gate_closing_start,
                             "time_gate_closing_stop":time_gate_closing_stop,
                             "time_levelling_start":time_levelling_start,
                             "time_levelling_stop":time_levelling_stop,
                             "time_gate_opening_start":time_gate_opening_start,
                             "time_gate_opening_stop":time_gate_opening_stop,
                             "wlev_A":wlev_A,
                             "wlev_B":wlev_B}
    return levelling_information


def calculate_vessel_departure_start_delay(
    lock_chamber,
    vessel,
    operation_index,
    direction,
    operation_stop_time,
):
    """
    Calculates the delay for a vessel to start leaving the lock.
    """
    if vessel is None:
        return pd.Timedelta(0)

    lock_complex = lock_chamber.lock_complex

    vessels = _get_vessels_from_planned_operation(
        lock_chamber,
        operation_index=operation_index,
    )

    vessel_index = vessels.index(vessel)

    if vessel_index == 0:
        return pd.Timedelta(0)

    # Retrieve departure timestamps
    vessel_planning = lock_complex.vessel_planning

    # Retrieve positions from cached vessel ID mapping
    vessel_ids = [v.id for v in vessels[:vessel_index + 1]]
    vessel_ids_array = vessel_planning["id"].to_numpy()

    # Last occurrence of each ID, preserving the current row positions
    last_mask = ~vessel_planning["id"].duplicated(keep="last").to_numpy()

    vessel_position_map = {
        vessel_id: position
        for position, vessel_id in enumerate(vessel_ids_array)
        if last_mask[position]
    }

    positions = np.fromiter(
        (vessel_position_map[vessel_id] for vessel_id in vessel_ids),
        dtype=np.intp,
        count=len(vessel_ids),
    )


    departure_times = (
        vessel_planning["time_lock_departure_stop"]
        .to_numpy()[positions]
    )

    # Calculate departure time of current vessel
    sailing_time_out = calculate_vessel_sailing_time_out_of_lock(
        lock_chamber,
        vessel,
        operation_index,
        direction,
    )

    departure_times[-1] = operation_stop_time + sailing_time_out

    # Calculate required delays between consecutive vessels
    gap_required = lock_chamber.sailing_out_time_gap_through_gate

    gaps = np.diff(departure_times)

    delays = np.maximum(
        pd.Timedelta(0),
        gap_required - gaps,
    )

    return pd.Timedelta(delays.sum())


def calculate_vessel_departure_start_time(lock_chamber, vessel, operation_index, direction, operation_stop_time):
    """
    Calculates the moment in time that a vessel can start leaving the lock

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    operation_index : int
        index of the lock operation
    direction : int
        the direction of the lock operation: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)

    Returns
    -------
    departure_start_time : pd.Timestamp
        the time that a vessel's departure process out of the lock can start
    """
    delay_to_departure = calculate_vessel_departure_start_delay(lock_chamber, vessel, operation_index, direction, operation_stop_time)
    departure_start_time = operation_stop_time + delay_to_departure
    return departure_start_time


def calculate_lock_departure_start_time(lock_chamber, vessel, operation_index, direction, operation_stop_time):
    """
    Calculates the moment in time the departure can start of a lock operation

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    operation_index : int
        index of the lock operation
    direction : int
        the direction of the lock operation: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)
    operation_stop_time : pd.Timestamp
        the time that the lock operation has stopped (i.e., gate have been opened again)

    Returns
    -------
    departure_start_time : pd.Timestamp
        the time that a lock operation's departure process can start
    """
    first_vessel = _get_first_vessel_of_lock_operation(lock_chamber, vessel, operation_index)
    time_departure_start = calculate_vessel_departure_start_time(lock_chamber, first_vessel, operation_index, direction, operation_stop_time)
    return time_departure_start


def calculate_vessel_sailing_time_out_of_lock(lock_chamber, vessel, operation_index, direction):
    """
    Calculates the sailing time for a vessel to sail from its position in the lock to the lock gate that have to be passed to sail out of the lock

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    operation_index : int
        index of the lock operation

    Returns
    -------
    departure_start_time : pd.Timestamp
        the time that a lock operation's departure process can start
    """
    vessels = _get_vessels_from_planned_operation(lock_chamber, operation_index=operation_index,)
    vessel_index = vessels.index(vessel)
    distance_to_lock = np.sum([vessel.L for vessel in vessels[:vessel_index]]) + 0.5 * vessel.L
    vessel_speed = _get_vessel_sailing_speed_out_lock(lock_chamber, vessel, direction)
    sailing_out_time = pd.Timedelta(seconds=0.)
    if vessel_speed:
        sailing_out_time = pd.Timedelta(seconds=distance_to_lock / vessel_speed)
    return sailing_out_time


def calculate_vessel_departure_stop_time(lock_chamber, vessel, operation_index, direction, operation_stop_time, time_departure_start = None):
    """
    Calculates the moment in time the departure process of a vessel stops

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    operation_index : int
        index of the lock operation
    direction : int
        the direction of the lock operation: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)
    operation_stop_time : pd.Timestamp
        the time that the lock operation has stopped (i.e., gate have been opened again)

    Returns
    -------
    time_departure_stop : pd.Timestamp
        the moment in time that a vessel's departure process stops
    """
    if vessel is None:
        return operation_stop_time
    if time_departure_start is None:
        time_departure_start = calculate_vessel_departure_start_time(lock_chamber, vessel, operation_index, direction, operation_stop_time)
    sailing_out_time = calculate_vessel_sailing_time_out_of_lock(lock_chamber, vessel, operation_index, direction)
    time_departure_stop = time_departure_start + sailing_out_time
    return time_departure_stop


def calculate_lock_departure_stop_time(lock_chamber, vessel, operation_index, direction, operation_stop_time):
    """
    Calculates the moment in time the departure process of a lock operation stops

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    operation_index : int
        index of the lock operation
    direction : int
        the direction of the lock operation: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)
    operation_stop_time : pd.Timestamp
        the time that the lock operation has stopped (i.e., gate have been opened again)

    Returns
    -------
    time_departure_stop : pd.Timestamp
        the moment in time that a lock operation's departure process stops
    """
    if vessel is None:
        return operation_stop_time
    last_vessel = _get_last_vessel_of_lock_operation(lock_chamber, vessel, operation_index)
    time_departure_stop = calculate_vessel_departure_stop_time(lock_chamber, last_vessel, operation_index, direction, operation_stop_time)
    return time_departure_stop


def calculate_vessel_passing_stop_time(lock_chamber, vessel, operation_index, direction, operation_stop_time):
    """
    Calculates the moment in time the vessel has reached the approach point at the other side of the lock (while sailing away from the lock)

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    operation_index : int
        index of the lock operation
    direction : int
        the direction of the lock operation: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)
    operation_stop_time : pd.Timestamp
        the time that the lock operation has stopped (i.e., gate have been opened again)

    Returns
    -------
    time_departure_stop : pd.Timestamp
        the moment in time the vessel has reached the approach point at the other side of the lock
    """
    time_departure_stop = calculate_vessel_departure_stop_time(lock_chamber, vessel, operation_index, direction, operation_stop_time)
    vessel_speed = _get_vessel_sailing_out_speed(lock_chamber, vessel, direction)

    sailing_distance_from_entry = lock_chamber.sailing_distance_to_crossing_point_B
    if direction:
        sailing_distance_from_entry = lock_chamber.sailing_distance_to_crossing_point_A

    if vessel_speed:
        time_departure_stop += pd.Timedelta(seconds = sailing_distance_from_entry/vessel_speed)
    return time_departure_stop


def calculate_lock_operation_stop_time(lock_chamber, vessel, operation_index, direction, operation_stop_time):
    """
    Calculates the moment in time a new lock operation can start

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    operation_index : int
        index of the lock operation
    direction : int
        the direction of the lock operation: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)
    operation_stop_time : pd.Timestamp
        the time that the lock operation has stopped (i.e., gate have been opened again)

    Returns
    -------
    time_operation_stop : pd.Timestamp
        the moment in time a new lock operation can start
    """
    if vessel is None:
        return operation_stop_time
    last_vessel = _get_last_vessel_of_lock_operation(lock_chamber, vessel, operation_index)
    time_operation_stop = calculate_vessel_passing_stop_time(lock_chamber, last_vessel, operation_index, direction, operation_stop_time)
    return time_operation_stop


def calculate_lock_gate_closing_time(lock_chamber, vessel, operation_index, direction, operation_stop_time):
    """
    Calculates the moment in time a new lock operation can start

    Parameters
    ----------
    vessel : type
        a type including the following parent-classes: PassesLockComplex, Identifiable, Movable, VesselProperties, ExtraMetadata, HasMultiDiGraph, HasOutput
    operation_index : int
        index of the lock operation
    direction : int
        the direction of the lock operation: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)
    operation_stop_time : pd.Timestamp
        the time that the lock operation has stopped (i.e., gate have been opened again)

    Returns
    -------
    time_operation_stop : pd.Timestamp
        the moment in time a new lock operation can start
    """
    lock_gate_closing_time = calculate_lock_departure_stop_time(lock_chamber, vessel, operation_index, direction, operation_stop_time)
    lock_gate_closing_time += lock_chamber.minimum_delay_to_close_gate
    return lock_gate_closing_time


def calculate_delay_previous_vessel_to_optimize_sailing_in_process(lock_chamber, vessel, previous_vessel, direction):
    # unpack the lock master's vessel planning
    lock_complex = lock_chamber.lock_complex
    vessel_planning = lock_complex.vessel_planning

    lock_end_node = lock_chamber.edge[0]
    if direction:
        lock_end_node = lock_chamber.edge[1]

    # information of vessel
    planning_index_vessel = _get_last_vessel_planning_index(vessel_planning, vessel.id)
    time_lock_entry_vessel = vessel_planning.loc[planning_index_vessel, 'time_lock_entry_start']

    # information of previous vessel
    planning_index_previous_vessel = vessel_planning[vessel_planning.id == previous_vessel.id].iloc[-1].name
    time_lock_entry_previous_vessel = vessel_planning.loc[planning_index_previous_vessel, 'time_lock_entry_start']
    sailing_information_previous_vessel = calculate_sailing_information_on_route_to_lock_complex(lock_complex,
                                                                                                 previous_vessel,
                                                                                                 lock_end_node)
    total_time_to_lock_previous_vessel = sailing_information_previous_vessel.Time.sum()
    total_distance_to_lock_previous_vessel = sailing_information_previous_vessel.Distance.sum()
    if sailing_information_previous_vessel.empty or total_time_to_lock_previous_vessel <= 0.0:
        return  0.

    # planning strategy information
    minimum_sailing_in_time_gap = datetime.timedelta(seconds=lock_chamber.sailing_in_time_gap_through_gate)

    # calculate gap in arrival time between vessels
    extra_sailing_in_time_gap = time_lock_entry_vessel - time_lock_entry_previous_vessel - minimum_sailing_in_time_gap
    if extra_sailing_in_time_gap.total_seconds() <= 0.0:
        return  0.

    # determine the optimum speed of the previous vessel to delay its arrival time
    average_speed = total_distance_to_lock_previous_vessel / total_time_to_lock_previous_vessel
    overruled_speed = np.max([lock_chamber.minimum_manoeuvrability_speed, total_distance_to_lock_previous_vessel /
                              (extra_sailing_in_time_gap.total_seconds() + total_time_to_lock_previous_vessel)])

    # calculate delay in arrival time of previous vessel
    arrival_delay_previous_vessel = total_distance_to_lock_previous_vessel / overruled_speed - \
                                    total_distance_to_lock_previous_vessel / average_speed

    return arrival_delay_previous_vessel


def calculate_optimal_approach_speed_information(lock_chamber, vessel, lock_end_node, waiting_time):
    # determines the sailing information of the vessel (i.e., speed, distance, time) over the edges from its current location to its first encountered lock gate
    lock_complex = lock_chamber.lock_complex
    sailing_information = calculate_sailing_information_on_route_to_lock_complex(lock_complex, vessel, lock_end_node)

    # skip function if no sailing information is available
    if sailing_information.empty:
        return pd.DataFrame()

    # determines the average speed of the vessel over its route and calculate the overruled speed of the vessel based on the waiting time
    average_speed = sailing_information.loc[:, 'distance'].sum() / sailing_information.loc[:, 'time'].sum()
    overruled_speed = np.max([lock_chamber.minimum_manoeuvrability_speed, sailing_information.loc[:, 'distance'].sum() / (
                sailing_information.loc[:, 'time'].sum() + waiting_time)])
    reversed_sailing_information = sailing_information.iloc[::-1]

    # loops over the sailing information of the edges to adhere to the overruled speed (averaged over the route), the stops if too much iterations are required or when the difference between the new average speed and the overruled speed are sufficiently close to each other or when there are no speeds to be reduced
    iteration = 0
    speed_mask = reversed_sailing_information.speed < lock_chamber.minimum_manoeuvrability_speed
    while not np.abs(average_speed - overruled_speed) <= 0.01 and not reversed_sailing_information[
        speed_mask].empty:
        if iteration == 100:
            break

        # the difference in new average speed and overrulled speed
        speed_difference = average_speed - overruled_speed

        # identifies all speeds that are still greater than the minimum required speed for manoevrability (safety), so that these speeds can be reduced -> adjust the speed and time
        speed_mask = reversed_sailing_information.speed > lock_chamber.minimum_manoeuvrability_speed
        reversed_sailing_information.loc[
            reversed_sailing_information[speed_mask].index, 'speed'] -= speed_difference
        reversed_sailing_information.loc[reversed_sailing_information[speed_mask].index, 'time'] = \
            reversed_sailing_information.loc[reversed_sailing_information[speed_mask].index, 'distance'] / \
            reversed_sailing_information.loc[reversed_sailing_information[speed_mask].index, 'speed']

        # if in the previous steps speeds have been reduced to less than the minimum manoevrability speed, then change these speeds to this minimum -> adjust again the speed and time
        speed_mask = reversed_sailing_information.speed < lock_chamber.minimum_manoeuvrability_speed
        reversed_sailing_information.loc[
            reversed_sailing_information[speed_mask].index, 'speed'] = lock_chamber.minimum_manoeuvrability_speed
        reversed_sailing_information.loc[reversed_sailing_information[speed_mask].index, 'time'] = \
            reversed_sailing_information.loc[reversed_sailing_information[speed_mask].index, 'distance'] / \
            reversed_sailing_information.loc[reversed_sailing_information[speed_mask].index, 'speed']

        # calculate the new average speed and increase the iteration number by one
        average_speed = reversed_sailing_information.Distance.sum() / reversed_sailing_information.Time.sum()
        iteration += 1
    return reversed_sailing_information.speed


def calculate_empty_lock_operation_information_and_update_planning(lock_chamber, operation_index, direction):
    lock_operation_information = calculate_lock_operation_information_and_update_planning(lock_chamber, None, operation_index, direction)
    return lock_operation_information


def calculate_lock_operation_information_and_update_planning(
    lock_chamber, vessel, operation_index, direction
):
    operation_planning = lock_chamber.lock_complex.operation_planning
    vessel_planning = lock_chamber.lock_complex.vessel_planning

    vessel_planning_index = None
    is_first_vessel = True
    is_last_vessel = True

    if vessel is not None:
        vessel_planning_index = _get_last_vessel_planning_index(
            vessel_planning, vessel.id
        )

        previous_entry_start = vessel_planning.at[
            vessel_planning_index, "time_lock_entry_start"
        ]
        previous_arrival = vessel_planning.at[
            vessel_planning_index, "time_arrival_at_approach_point"
        ]

        vessel_planning.at[
            vessel_planning_index, "operation_index"
        ] = operation_index

    operation_info = _get_operation_info(
        lock_chamber, operation_index
    )

    index = len(operation_planning)

    if not operation_info.empty:
        index = operation_info.name

    operation_planning.at[index, "operation_index"] = operation_index
    operation_planning.at[index, "lock_chamber"] = lock_chamber.name

    lock_operation_information = _get_information_for_lock_operation(
        lock_chamber, operation_index, direction
    )

    if vessel is not None:
        lock_operation_information["capacity_L"] -= vessel.L

        other_vessels_in_lock = lock_operation_information["vessels"]
        vessels = other_vessels_in_lock.copy()
        vessels.append(vessel)

        lock_operation_information["vessels"] = vessels

        _update_lock_vessel_planning(
            lock_chamber,
            vessel_planning_index,
            lock_operation_information
        )

    _update_lock_operation_planning(
        lock_chamber, operation_index, lock_operation_information
    )

    if vessel is not None:
        is_first_vessel = _check_if_vessel_is_first_vessel(
            lock_chamber, vessel, operation_index
        )
        is_last_vessel = _check_if_vessel_is_last_vessel(
            lock_chamber, vessel, operation_index
        )

    arrival_information = calculate_lock_operation_start_information(
        lock_chamber, vessel, operation_index, direction
    )

    if vessel is not None:
        sailing_time_from_approach_point_to_lock = (
            previous_entry_start - previous_arrival
        )

        arrival_information["time_arrival_at_approach_point"] = (
            arrival_information["time_lock_entry_start"]
            - sailing_time_from_approach_point_to_lock
        )

        _update_lock_vessel_planning(
            lock_chamber, vessel_planning_index, arrival_information
        )

    if not is_first_vessel:
        for info in [
            "time_potential_lock_gate_opening_stop",
            "time_lock_operation_start",
            "time_lock_entry_start"
        ]:
            arrival_information.pop(info, None)

    _update_lock_operation_planning(
        lock_chamber, operation_index, arrival_information
    )

    levelling_information = calculate_lock_operation_times(
        lock_chamber,
        operation_index=operation_index,
        start_time=arrival_information["time_lock_entry_stop"],
        vessel=vessel,
        direction=direction
    )

    if vessel is not None:
        _update_lock_vessel_planning(
            lock_chamber, vessel_planning_index, levelling_information
        )

    _update_lock_operation_planning(
        lock_chamber, operation_index, levelling_information
    )

    try:
        delay = (
            levelling_information["time_gate_opening_stop"]
            - operation_planning.at[
                index, "time_lock_departure_start"
            ]
        )
    except (KeyError, TypeError):
        delay = pd.Timedelta(0)

    if vessel is not None and delay > pd.Timedelta(0):

        mask = ~vessel_planning["id"].duplicated(keep="last")

        vessel_indices = dict(
            zip(
                vessel_planning.loc[mask, "id"],
                vessel_planning.index[mask]
            )
        )

        indices = [
            vessel_indices[other_vessel.id]
            for other_vessel in other_vessels_in_lock
        ]

        columns = [
            "time_lock_departure_start",
            "time_lock_departure_stop",
            "time_lock_operation_stop",
            "time_potential_lock_gate_closure_start"
        ]

        vessel_planning.loc[indices, columns] = (
            vessel_planning.loc[indices, columns] + delay
        )

    departure_information = calculate_lock_departure_information(
        lock_chamber,
        vessel,
        operation_index,
        direction,
        levelling_information
    )

    if vessel is not None:
        _update_lock_vessel_planning(
            lock_chamber, vessel_planning_index, departure_information
        )

    if not is_first_vessel and delay > pd.Timedelta(0):
        first_vessel_index = vessel_indices[
            other_vessels_in_lock[0].id
        ]

        departure_information["time_lock_departure_start"] = (
            vessel_planning.at[
                first_vessel_index, "time_lock_departure_start"
            ]
        )

    if is_last_vessel:
        _update_lock_operation_planning(
            lock_chamber, operation_index, departure_information
        )

    _update_future_lock_operations_by_lock_delay_previous_operation(
        lock_chamber,
        operation_index,
        departure_information
    )

    lock_operation_information = {
        **lock_operation_information,
        **arrival_information,
        **levelling_information,
        **departure_information
    }

    return lock_operation_information



def calculate_vessel_approach_information(lock_complex, vessel, direction):
    vessel_planning = lock_complex.vessel_planning
    vessel_index = _get_last_vessel_planning_index(vessel_planning, vessel.id)
    lineup_area = None
    lock_chamber = lock_complex.lock_chambers[vessel_planning.loc[vessel_index, 'lock_chamber']]
    if len(lock_complex.lineup_areas):
        lineup_area = lock_complex.lineup_areas[vessel_planning.loc[vessel_index, 'lineup_area']]
    waiting_area = lock_complex.waiting_areas[vessel_planning.loc[vessel_index, 'waiting_area']]

    node_from, node_to = _get_lock_operation_to_and_from_node(lock_chamber, direction)
    current_time = datetime.datetime.fromtimestamp(vessel.env.now)
    sailing_time_to_waiting_area = calculate_sailing_time_to_waiting_area(waiting_area, vessel)[0]
    sailing_time_to_lineup_area = calculate_sailing_time_to_lineup_area(lineup_area, vessel)
    sailing_time_to_approach, sailing_time_to_lock = calculate_sailing_time_to_approach_point_and_lock_gate(lock_chamber, vessel, direction)
    sailing_time_to_pass_lock = calculate_sailing_time_to_pass_lock(lock_chamber, vessel)
    delay = calculate_delay_until_arrival_within_operational_hours(lock_chamber, current_time + sailing_time_to_lock)
    vessel_information = {}
    vessel_information['time_of_registration'] = current_time
    vessel_information['time_of_acceptance'] = current_time
    vessel_information['node_from'] = node_from
    vessel_information['node_to'] = node_to
    vessel_information['time_arrival_at_waiting_area'] = current_time + sailing_time_to_waiting_area + delay
    vessel_information['time_arrival_at_lineup_area'] = current_time + sailing_time_to_lineup_area + delay
    vessel_information['time_arrival_at_approach_point'] = current_time + sailing_time_to_approach + delay
    vessel_information['time_lock_entry_start'] = current_time + sailing_time_to_lock + delay
    vessel_information['time_to_traverse_waterway_without_lock'] = current_time + sailing_time_to_pass_lock
    vessel_information['delay'] = delay
    return vessel_information


def calculate_lock_distances_to_nodes_of_edge_from_geometry(lock_chamber, m = False):
    if not m and not isinstance(lock_chamber.geometry, Polygon):
        raise ValueError('Given lock geometry is not a Polygon')
    if m and not isinstance(lock_chamber.geometry_m, Polygon):
        raise ValueError('Given lock geometry is not a Polygon')

    edge_geometry = get_geometry_of_edge(lock_chamber.env.graph,lock_chamber.edge)
    edge_geometry_m = transform_geometry(edge_geometry, epsg_out = lock_chamber.crs_m)
    if not m:
        lock_chamber.geometry_m = transform_geometry(lock_chamber.geometry, epsg_out = lock_chamber.crs_m)
    intersected_edge = edge_geometry_m.intersection(lock_chamber.geometry_m)
    locations_of_lock_gate = [Point(coords) for coords in intersected_edge.coords]
    if len(locations_of_lock_gate) < 2:
        raise ValueError(f'Given lock geometry is not valid -> leads to {len(locations_of_lock_gate)} intersection points (which should be 2 at minimum).')
    locations_of_lock_gate = [locations_of_lock_gate[0],locations_of_lock_gate[-1]]
    distance_from_start_node_to_lock_gate_A = 0
    distance_from_end_node_to_lock_gate_B = 0
    for index, location_of_lock_gate in enumerate(locations_of_lock_gate):
        distance_from_start_node = edge_geometry_m.project(location_of_lock_gate)
        if not index:
            distance_from_start_node_to_lock_gate_A = distance_from_start_node
        else:
            distance_from_end_node_to_lock_gate_B = edge_geometry_m.length - distance_from_start_node
    return distance_from_start_node_to_lock_gate_A, distance_from_end_node_to_lock_gate_B


def calculate_lock_dimensions_from_geometry(lock_chamber, m=False):
    if not m:
        lock_chamber.geometry_m = transform_geometry(
            lock_chamber.geometry, epsg_out=lock_chamber.crs_m
        )

    rect = lock_chamber.geometry_m.minimum_rotated_rectangle
    coords = list(rect.exterior.coords)[:-1]

    edges = []
    edge_vectors = []

    for i in range(len(coords)):
        x1, y1 = coords[i]
        x2, y2 = coords[(i + 1) % len(coords)]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)

        edges.append(length)
        edge_vectors.append((dx, dy))

    # Find unique edge lengths (length & width)
    unique = sorted(set(round(e, 8) for e in edges), reverse=True)
    length = unique[0]
    width = unique[1]

    # Find the vector corresponding to the longest edge
    for e, (dx, dy) in zip(edges, edge_vectors):
        if round(e, 8) == round(length, 8):
            angle_rad = math.atan2(dy, dx)
            break

    angle_deg = math.degrees(angle_rad)

    return length, width, angle_deg


def create_rotated_rectangle_from_center(centroid, length, width, angle_deg):
    cx, cy = centroid.x, centroid.y

    # Half dimensions
    dx = length / 2
    dy = width / 2

    # Step 1: axis-aligned rectangle centered at origin
    rect = Polygon([
        (-dx, -dy),
        ( dx, -dy),
        ( dx,  dy),
        (-dx,  dy)
    ])

    # Step 2: rotate (around origin)
    rect_rot = affinity.rotate(rect, angle_deg, origin=(0, 0), use_radians=False)

    # Step 3: translate to centroid
    rect_final = affinity.translate(rect_rot, xoff=cx, yoff=cy)

    return rect_final


def calculate_and_check_lock_dimensions(lock_chamber):
    if not lock_chamber.lock_depth:
        raise ValueError(f'Invalid lock depth: {lock_chamber.lock_depth} (should be > 0).')
    if not lock_chamber.lock_length and not (lock_chamber.geometry is None or lock_chamber.geometry_m is None):
        raise ValueError(f'Invalid lock length: {lock_chamber.lock_length} (should be > 0).')
    if not lock_chamber.lock_width and not (lock_chamber.geometry is None or lock_chamber.geometry_m is None):
        raise ValueError(f'Invalid lock length: {lock_chamber.lock_width} (should be > 0).')
    if (lock_chamber.geometry is not None or lock_chamber.geometry_m is not None):
        if lock_chamber.geometry is not None:
            m = False
        else:
            m = True
        lock_length, lock_width, lock_angle = calculate_lock_dimensions_from_geometry(lock_chamber, m=m)
        if not lock_chamber.lock_length:
            lock_chamber.lock_length = lock_length
        if not lock_chamber.lock_width:
            lock_chamber.lock_width = lock_width
        else:
            if not m:
                polygon = transform_geometry(
                    lock_chamber.geometry, epsg_out=lock_chamber.crs_m
                )
                lock_chamber.geometry_m = create_rotated_rectangle_from_center(
                    polygon.centroid, lock_chamber.lock_length, lock_chamber.lock_width, lock_angle)
            else:
                polygon = lock_chamber.geometry_m
                lock_chamber.geometry_m = create_rotated_rectangle_from_center(
                    polygon.centroid, lock_chamber.lock_length, lock_chamber.lock_width, lock_angle)
            lock_chamber.geometry = transform_geometry(
                lock_chamber.geometry_m, epsg_in=lock_chamber.crs_m, epsg_out='EPSG:4326'
            )


def calculate_time_to_open_gate(
        lock_chamber, operation_index, direction, gate_required_to_be_open, wlev_init = None, new_operation = False):
    """
    Determines the time to finish the levelling process and the gate opening process

    Parameters
    ----------
    operation_index : int
        index of the lock operation
    direction : int
        the direction of the lock operation: 0 (direction from node_A to node_B) or 1 (direction from node_B to node_A)
    gate_required_to_be_open : pd.Timestamp
        the moment in time that the gate are required to be opened

    Returns
    -------
    operation_time : pd.Timedelta
        the time to finish the levelling process and the gate opening process
    """
    operation_start_time = gate_required_to_be_open - pd.Timedelta(seconds=lock_chamber.gate_opening_time)

    levelling_information = calculate_lock_operation_times(
        lock_chamber,
        operation_index=operation_index,
        start_time=operation_start_time,
        direction=direction,
        wlev_init = wlev_init,
        new_operation = new_operation,
    )

    levelling_time = levelling_information["time_levelling_stop"] - levelling_information["time_levelling_start"]
    operation_time = levelling_time + pd.Timedelta(seconds=lock_chamber.gate_opening_time)
    return operation_time


def _get_ship_volume_in_levelling(df_operations, phase_info):
    """Volume of the vessels in the lock chamber during the levelling of a phase

    Parameters
    ----------
    df_operations : pd.DataFrame
        the levelling cycles of the lock chamber (from get_levelling_cycles) with the column volume_of_vessels_in_lock;
        has no levelling columns when no lock operation has been logged yet
    phase_info : pd.Series
        the phase with time_start and time_stop

    Returns
    -------
    ship_volume : float
        the volume of the vessels in the first levelling cycle within the phase [m3] (0 if there is none)
    """
    # without levelling cycles the dataframe has no columns with the times of the levelling to select on
    if df_operations.empty:
        return 0.

    # the levelling cycles that are completely within the phase
    levelling_event_df = df_operations[(df_operations.leveling_start >= phase_info.time_start) &
                                       (df_operations.leveling_stop <= phase_info.time_stop)]
    if levelling_event_df.empty:
        return 0.
    return levelling_event_df.iloc[0].volume_of_vessels_in_lock


def calculate_ZSF_eventttable(lock_chamber):
    lock_df = pd.DataFrame(lock_chamber.logbook)
    if lock_df.empty:
        return pd.DataFrame()

    df_operations = get_levelling_cycles(lock_chamber)
    df_operations['vessels'] = [[]]*len(df_operations)
    df_operations['volume_of_vessels_in_lock'] = 0.
    vessel_info = get_vessels_per_cycle(lock_chamber)
    df_vessels = pd.DataFrame(vessel_info)
    simulated_vessels = lock_chamber.env.vessels
    if not df_vessels.empty:
        for operation_nr, operation_info in df_operations.iterrows():
            vessel_ids = df_vessels[df_vessels.cycle_nr == operation_nr].vessel_id.to_list()
            volume_of_vessels_in_lock = 0.
            for vessel_id in vessel_ids:
                vessel = simulated_vessels[simulated_vessels.id == vessel_id].iloc[-1].obj
                volume_of_vessels_in_lock += vessel.L*vessel.B*vessel.T
            df_operations.at[operation_nr, 'volume_of_vessels_in_lock'] = volume_of_vessels_in_lock
    zsf_events_new = pd.DataFrame(
        columns=['time_start', 'time_stop', 'head_sea', 'head_lake', 'routine', 'salinity_sea', 'salinity_lake',
                 'ship_volume_lake_to_sea', 'ship_volume_sea_to_lake', 't_level', 't_open_lake', 't_open_sea',
                 'temperature_lake', 'temperature_sea'])

    zsf_events = pd.DataFrame()
    if hasattr(lock_chamber, 'zsf_events'):
        zsf_events = lock_chamber.zsf_events
        zsf_events = zsf_events.reset_index()

    new_indexes = []
    for index, info in lock_df.iterrows():
        if info.Message not in ["Lock gate closing start", "Lock gate opening start", "Lock levelling stop"]:
            continue
        if info.Message == "Lock gate closing start" and index:
            continue

        last_event_idx_old = len(zsf_events)
        event_idx = len(zsf_events_new)
        if not zsf_events.empty and event_idx in zsf_events.index and event_idx < last_event_idx_old - 4:
            zsf_events_new.loc[event_idx, :] = zsf_events.loc[event_idx, :]
            continue

        t_level = 0
        t_open_lake = 0
        t_open_sea = 0
        
        if not index and info.Message == "Lock gate closing start":
            time_stop = info.Timestamp + pd.Timedelta(seconds=lock_chamber.gate_opening_time) / 2
            duration = (time_stop - lock_chamber.env.simulation_start).total_seconds()
            if info.Value == lock_chamber.node_sea:
                routine = 'Gate open at sea'
                t_open_sea = duration
            else:
                routine = 'Gate open at lake'
                t_open_lake = duration
            time_start = lock_chamber.env.simulation_start

        elif info.Message == "Lock gate opening start":
            future_lock_df = lock_df.loc[index:]
            future_gate_closing_df = future_lock_df[future_lock_df.Message == "Lock gate closing stop"]
            time_start = info.Timestamp + pd.Timedelta(seconds=lock_chamber.gate_opening_time) / 2
            if future_gate_closing_df.empty:
                time_stop = datetime.datetime.fromtimestamp(lock_chamber.env.now) + \
                            pd.Timedelta(seconds=lock_chamber.gate_closing_time)/2
                duration = (time_stop - time_start).total_seconds()
            else:
                time_stop = future_gate_closing_df.iloc[0].Timestamp - pd.Timedelta(
                    seconds=lock_chamber.gate_closing_time) / 2
                duration = (time_stop - time_start).total_seconds()

            if info.Value == lock_chamber.node_sea:
                routine = 'Gate open at sea'
                t_open_sea = duration
            else:
                routine = 'Gate open at lake'
                t_open_lake = duration

        elif info.Message == "Lock levelling stop":
            past_lock_df = lock_df.loc[:index]
            levelling_start_info = past_lock_df[past_lock_df.Message == "Lock levelling start"].iloc[-1]
            time_start = levelling_start_info.Timestamp - pd.Timedelta(seconds=lock_chamber.gate_closing_time) / 2
            time_stop = info.Timestamp + pd.Timedelta(seconds=lock_chamber.gate_opening_time) / 2
            duration = (time_stop - time_start).total_seconds()
            if info.Value == lock_chamber.node_sea:
                routine = 'Levelling to sea'
                t_level = duration
            else:
                routine = 'Levelling to lake'
                t_level = duration

        hydromanager = HydrodynamicDataManager()
        time_start = np.datetime64(time_start)
        time_stop = np.datetime64(time_stop)
        head_sea = hydromanager._get_hydrodynamic_data_value(time_start, lock_chamber.node_sea, 'Water level')
        head_lake = hydromanager._get_hydrodynamic_data_value(time_start, lock_chamber.node_lake, 'Water level')
        salinity_sea = hydromanager._get_hydrodynamic_data_value(time_start, lock_chamber.node_sea, 'Salinity')
        salinity_lake = hydromanager._get_hydrodynamic_data_value(time_start, lock_chamber.node_lake, 'Salinity')
        temperature_sea = hydromanager._get_hydrodynamic_data_value(time_start, lock_chamber.node_sea, 'Temperature')
        temperature_lake = hydromanager._get_hydrodynamic_data_value(time_start, lock_chamber.node_lake, 'Temperature')
        ship_volume_lake_to_sea = 0.
        ship_volume_sea_to_lake = 0.
        zsf_events_new.loc[event_idx, :] = [time_start, time_stop, head_sea, head_lake, routine, salinity_sea,
                                            salinity_lake, ship_volume_lake_to_sea, ship_volume_sea_to_lake, t_level,
                                            t_open_lake, t_open_sea, temperature_lake, temperature_sea]
        new_indexes.append(event_idx)

    zsf_events = zsf_events_new.copy()
    for phase_idx, phase_info in zsf_events[zsf_events.routine.isin(['Levelling to lake','Levelling to sea'])].iterrows():
        if phase_idx not in new_indexes:
            continue 

        ship_volume = _get_ship_volume_in_levelling(df_operations, phase_info)

        if phase_info.routine == 'Levelling to sea':
            zsf_events.loc[phase_idx, 'ship_volume_lake_to_sea'] = ship_volume
            if phase_idx - 1 >= 0:
                zsf_events.loc[phase_idx - 1, 'ship_volume_lake_to_sea'] = zsf_events.loc[phase_idx, 'ship_volume_lake_to_sea']
            if phase_idx + 1 < len(zsf_events):
                zsf_events.loc[phase_idx + 1, 'ship_volume_lake_to_sea'] = zsf_events.loc[phase_idx, 'ship_volume_lake_to_sea']
        elif phase_info.routine == 'Levelling to lake':
            zsf_events.loc[phase_idx, 'ship_volume_sea_to_lake'] = ship_volume
            if phase_idx - 1 >= 0:
                zsf_events.loc[phase_idx - 1, 'ship_volume_sea_to_lake'] = zsf_events.loc[phase_idx, 'ship_volume_sea_to_lake']
            if phase_idx + 1 < len(zsf_events):
                zsf_events.loc[phase_idx + 1, 'ship_volume_sea_to_lake'] = zsf_events.loc[phase_idx, 'ship_volume_sea_to_lake']

    # #Correcting events for varying water levels
    for index in zsf_events[zsf_events.routine == 'Levelling to sea'].index:
        if index not in new_indexes:
            continue
        iloc = zsf_events.index.get_loc(index)
        zsf_events.loc[index, 'head_sea'] = zsf_events.iloc[iloc + 1]['head_sea']

    for index in zsf_events[zsf_events.routine == 'Levelling to lake'].index:
        if index not in new_indexes:
            continue
        iloc = zsf_events.index.get_loc(index)
        zsf_events.loc[index, 'head_lake'] = zsf_events.iloc[iloc + 1]['head_lake']

    zsf_events = zsf_events.set_index(['time_start','time_stop'])
    lock_chamber.zsf_events = zsf_events.copy()
    return zsf_events


def calculate_exchange_current_speed(lock_chamber, state_a, parameters_b, side='sea'):
    salinity_frac_lock = (state_a['salinity_lock'] - parameters_b['salinity_lake']) / \
                         (parameters_b['salinity_sea'] - parameters_b['salinity_lake'])
    temperature_lock = (1 - salinity_frac_lock) * parameters_b['temperature_lake'] + \
                       (salinity_frac_lock) * parameters_b['temperature_sea']
    rho_lake = salinity_psu_to_density(parameters_b['salinity_lake'], parameters_b['temperature_lake'])
    rho_lock = salinity_psu_to_density(state_a['salinity_lock'], temperature_lock)
    rho_sea = salinity_psu_to_density(parameters_b['salinity_sea'], parameters_b['temperature_sea'])
    if side == 'sea':
        delta_rho = rho_sea - rho_lock
    else:
        delta_rho = rho_lock - rho_lake
    rho_avg = np.average([rho_sea, rho_lake])
    exchange_current_velocity = 0.5 * np.sqrt(
        9.81 * (lock_chamber.lock_depth + state_a['head_lock']) * delta_rho * (1 / rho_avg))
    return exchange_current_velocity


def calculate_water_exchange_fluxes(lock_chamber, zsf_events = None):
    import pyzsf
        
    zsf_events_was_none = False
    if zsf_events is None:
        zsf_events_was_none = True
        zsf_events = calculate_ZSF_eventttable(lock_chamber)
    if zsf_events.empty:
        return pd.DataFrame()

    # The results of an earlier calculation of this lock chamber are kept, except for the last 3 phases, which are
    # calculated again. There are no earlier results (skiprows is 0) the first time that the fluxes are calculated.
    zsf_results = getattr(lock_chamber, "ZSF_results", None)
    if zsf_results is None:
        skiprows = 0
    else:
        skiprows = max(len(zsf_results) - 3, 0)

    lock_parameters = {
        "lock_length": lock_chamber.lock_length,
        "lock_width": lock_chamber.lock_width,
        "lock_bottom": -lock_chamber.lock_depth, }

    mitigation_parameters = {
        "density_current_factor_lake": 1.0,
        "density_current_factor_sea": 1.0,
        "distance_door_bubble_screen_lake": 0.0,
        "distance_door_bubble_screen_sea": 0.0,
        "flushing_discharge_high_tide": 0.0,
        "flushing_discharge_low_tide": 0.0,
        "sill_height_lake": 0.0,
        "sill_height_sea": 0.0,
    }

    if skiprows > 0 and zsf_events_was_none:
        zsf_events = zsf_events.iloc[skiprows:].copy()
    else:
        skiprows = 0

    if zsf_events.empty:
        if not hasattr(lock_chamber, 'ZSF_results'):
            return pd.DataFrame()
        return lock_chamber.ZSF_results

    lockage = list(zsf_events.to_dict("records"))[0].copy()
    lockage.pop("routine")
    lockage.pop("t_open_lake")
    lockage.pop("t_open_sea")
    lockage.pop("t_level")
    lockages = list(zsf_events.to_dict("records"))

    if skiprows:
        init_salinity_lock = lock_chamber.ZSF_results.salinity_lock_stop.iloc[-3]
        head_lock = lock_chamber.ZSF_results.head_lock_stop.iloc[-3]
    else:
        init_salinity_lock = lock_chamber.salinity_init
        head_lock = lock_chamber.water_level_init

    ZSF = pyzsf.ZSFUnsteady(sal_lock=init_salinity_lock, head_lock=head_lock, **lockage, **lock_parameters, **mitigation_parameters)
    all_results = []
    for lockage_nr, parameters in enumerate(lockages):
        routine = parameters.pop("routine")
        t_open_lake = parameters.pop("t_open_lake")
        t_open_sea = parameters.pop("t_open_sea")
        t_level = parameters.pop("t_level")
        t_flushing = parameters.pop("t_flushing", 0.)
        if skiprows and not lockage_nr:
            t_open_lake = 0.
            t_open_sea = 0.
        initial_ZSF_state = ZSF.state.copy()
        initial_ZSF_state = {'salinity_lock_start': initial_ZSF_state['salinity_lock'],
                             'saltmass_lock_start': initial_ZSF_state['saltmass_lock'],
                             'volume_ship_in_lock_start': initial_ZSF_state['volume_ship_in_lock'],
                             'head_lock_start': initial_ZSF_state['head_lock']}

        if ZSF.state['salinity_lock'] > parameters['salinity_sea']:
            parameters['salinity_sea'] = ZSF.state['salinity_lock']
        if ZSF.state['salinity_lock'] < parameters['salinity_lake']:
            parameters['salinity_lake'] = ZSF.state['salinity_lock']

        if routine == 'Levelling to lake':
            assert t_level > 0
            results = ZSF.step_phase_1(t_level, **parameters)
        elif routine == 'Levelling to sea':
            assert t_level > 0
            results = ZSF.step_phase_3(t_level, **parameters)
        elif routine == 'Gate open at sea' or routine == 'Gate open at lake':
            #Pre phase
            if routine == 'Gate open at sea':
                ZSF.state["head_lock"] = parameters['head_sea']
                initial_ZSF_state['volume_ship_in_lock_start'] = parameters['ship_volume_lake_to_sea']
            else:
                ZSF.state["head_lock"] = parameters['head_lake']
                initial_ZSF_state['volume_ship_in_lock_start'] = parameters['ship_volume_sea_to_lake']

            #Phase a)
            parameters_a = parameters.copy()
            if routine == 'Gate open at sea':
                parameters_a['ship_volume_sea_to_lake'] = 0.
                results_a = ZSF.step_phase_4(0., **parameters_a)
            else:
                parameters_a['ship_volume_lake_to_sea'] = 0.
                results_a = ZSF.step_phase_2(0., **parameters_a)
            state_a = ZSF.state.copy()

            #Phase b)
            parameters_b = parameters.copy()
            parameters_b['ship_volume_lake_to_sea'] = 0.
            parameters_b['ship_volume_sea_to_lake'] = 0.
            if routine == 'Gate open at sea':
                results_b = ZSF.step_phase_4(t_open_sea, **parameters_b)
            else:
                results_b = ZSF.step_phase_2(t_open_lake, **parameters_b)
            state_b = ZSF.state.copy()

            # Phase c)
            parameters_c = parameters.copy()
            if routine == 'Gate open at sea':
                parameters_c['ship_volume_lake_to_sea'] = 0.
                results_c = ZSF.step_phase_4(0., **parameters)
            else:
                parameters_c['ship_volume_sea_to_lake'] = 0.
                results_c = ZSF.step_phase_2(0., **parameters)
            state_c = ZSF.state.copy()

            results = {}
            results['discharge_from_sea'] = 0.
            results['discharge_from_lake'] = 0.
            results['discharge_to_lake'] = 0.
            results['discharge_to_sea'] = 0.
            results['volume_from_lake'] = 0.
            results['volume_from_sea'] = 0.
            results['volume_to_lake'] = 0.
            results['volume_to_sea'] = 0.
            results['mass_transport_sea'] = 0.
            results['mass_transport_lake'] = 0.
            for subphase_nr, substate, subresults in zip(['a','b','c'],
                                                         [state_a, state_b, state_c],
                                                         [results_a, results_b, results_c]):
                results[f'salinity_lock_{subphase_nr}'] = substate['salinity_lock']
                results[f'saltmass_lock_{subphase_nr}'] = substate['saltmass_lock']
                exchange_current_velocity = calculate_exchange_current_speed(lock_chamber, state_a, parameters_b, 'sea')
                results[f'exchange_current_velocity'] = exchange_current_velocity
                results[f'discharge_from_lake_{subphase_nr}'] = subresults['discharge_from_lake']
                results[f'discharge_from_sea_{subphase_nr}'] = subresults['discharge_from_sea']
                results[f'discharge_to_lake_{subphase_nr}'] = subresults['discharge_to_lake']
                results[f'discharge_to_sea_{subphase_nr}'] = subresults['discharge_to_sea']
                results[f'volume_from_lake_{subphase_nr}'] = subresults['volume_from_lake']
                results[f'volume_from_sea_{subphase_nr}'] = subresults['volume_from_sea']
                results[f'volume_to_lake_{subphase_nr}'] = subresults['volume_to_lake']
                results[f'volume_to_sea_{subphase_nr}'] = subresults['volume_to_sea']
                results[f'mass_transport_sea_{subphase_nr}'] = subresults['mass_transport_sea']
                results[f'mass_transport_lake_{subphase_nr}'] = subresults['mass_transport_lake']
                results['discharge_from_sea'] += subresults['discharge_from_sea']
                results['discharge_from_lake'] += subresults['discharge_from_lake']
                results['discharge_to_lake'] += subresults['discharge_to_lake']
                results['discharge_to_sea'] += subresults['discharge_to_sea']
                results['volume_from_lake'] += subresults['volume_from_lake']
                results['volume_from_sea'] += subresults['volume_from_sea']
                results['volume_to_lake'] += subresults['volume_to_lake']
                results['volume_to_sea'] += subresults['volume_to_sea']
                results['mass_transport_sea'] += subresults['mass_transport_sea']
                results['mass_transport_lake'] += subresults['mass_transport_lake']
        elif routine in {-2, -4}:
            results = ZSF.step_flush_doors_closed(t_flushing, **parameters)
        else:
            raise Exception(f"Unknown routine '{routine}'")

        for key,value in initial_ZSF_state.items():
            results[key] = value

        results['salinity_lock_stop'] = ZSF.state['salinity_lock']
        results['saltmass_lock_stop'] = ZSF.state['saltmass_lock']
        results['volume_ship_in_lock_stop'] = ZSF.state['volume_ship_in_lock']
        results['head_lock_stop'] = ZSF.state['head_lock']
        if skiprows and not lockage_nr:
            index = zsf_events.index[1:]
            zsf_events_to_concat = zsf_events.iloc[1:]
            continue
        all_results.append(results)
        if not skiprows:
            index = zsf_events.index
            zsf_events_to_concat = zsf_events

    ZSF_results = pd.concat([zsf_events_to_concat,pd.DataFrame(all_results, index=index)],axis=1)
    ZSF_results = ZSF_results.reset_index()
    if hasattr(lock_chamber, 'ZSF_results') and not lock_chamber.ZSF_results.empty:
        for _, info in ZSF_results.iterrows():
            if info.time_start in lock_chamber.ZSF_results.time_start.values:
                index = lock_chamber.ZSF_results[lock_chamber.ZSF_results.time_start == info.time_start].index[-1]
                lock_chamber.ZSF_results.loc[index, :] = info
            else:
                lock_chamber.ZSF_results.loc[len(lock_chamber.ZSF_results), :] = info
    else:
        lock_chamber.ZSF_results = ZSF_results.copy()
    lock_chamber.ZSF_results = lock_chamber.ZSF_results.reset_index(drop = True)
    return ZSF_results


def calculate_aggregated_water_exchange_fluxes(lock_chamber, ZSF_results):
    # Aggregate results
    duration_ts = (lock_chamber.env.simulation_stop - lock_chamber.env.simulation_start)
    duration = duration_ts.total_seconds()

    overall_results = {}
    overall_mass_to_sea = 0.0
    overall_mass_to_lake = 0.0

    for results in ZSF_results.to_dict("records"):
        for k, v in results.items():
            if k.startswith(("volume_", "mass_")):
                overall_results[k] = overall_results.get(k, 0.0) + v

        overall_mass_to_sea += results["volume_to_sea"] * results["salinity_to_sea"]
        overall_mass_to_lake += results["volume_to_lake"] * results["salinity_to_lake"]

    overall_results["salinity_to_sea"] = overall_mass_to_sea / overall_results["volume_to_sea"]
    overall_results["salinity_to_lake"] = overall_mass_to_lake / overall_results["volume_to_lake"]

    overall_discharges = {}
    for k, v in overall_results.items():
        if k.startswith("volume_"):
            overall_discharges[f"discharge_{k[7:]}"] = v / duration
    overall_results.update(overall_discharges)

    return overall_results


def calculate_lock_salinity_and_saltmass(lock_chamber, ZSF_results = None):
    if ZSF_results is None:
        ZSF_results = calculate_water_exchange_fluxes(lock_chamber)

    for idx, phase in ZSF_results.iterrows():
        if phase.routine in ['Gate open at sea', 'Gate open at lake']:
            t_open = (phase.time_stop - phase.time_start).total_seconds()
            lock_water_depth = (phase.head_lock_start + lock_chamber.lock_depth)
            lock_volume = lock_water_depth * lock_chamber.lock_length * lock_chamber.lock_width
            saltmass_when_fully_exchanged = lock_volume * phase.salinity_lake
            if phase.routine == 'Gate open at sea':
                saltmass_when_fully_exchanged = lock_volume * phase.salinity_sea
            saltmass_start = phase.saltmass_lock_a
            saltmass_stop = phase.saltmass_lock_b
            # The salt mass in the lock chamber follows the salt mass of the sea (or lake) as exchange_frac = tanh(t / t_exch)
            # during the time that the gate is open (see the loop below). The exchange time t_exch follows from the salt mass
            # at the end of the phase, which is exchange_frac = (saltmass_stop - saltmass_start) / (fully exchanged - start):
            #     t_exch = t_open / atanh(exchange_frac)
            # If there is no useful exchange fraction, the exchange time is 30 minutes.
            try:
                exchange_frac = np.nan
                if phase.routine == 'Gate open at sea' and (saltmass_when_fully_exchanged - saltmass_start):
                    exchange_frac = (saltmass_stop - saltmass_start)/(saltmass_when_fully_exchanged - saltmass_start)
                elif phase.routine == 'Gate open at lake' and (saltmass_when_fully_exchanged - saltmass_start):
                    exchange_frac = (saltmass_stop - saltmass_start)/(saltmass_when_fully_exchanged - saltmass_start)
                t_exch = t_open / math.atanh(exchange_frac)
                if pd.isna(exchange_frac):
                    t_exch = 1800.
            except (ZeroDivisionError, ValueError):
                # nothing was exchanged (atanh(0) = 0, so a division by zero), or the exchange fraction is outside (-1, 1),
                # where atanh is not defined (e.g. a lock that is fully exchanged)
                t_exch = 1800.
            dt = lock_chamber.time_step
            time_index_lock_start = np.abs(lock_chamber.time - phase.time_start).argmin()
            time_series = np.arange(0., t_open, dt)
            lock_salinity_t = []
            lock_saltmass_t = []
            for t in time_series:
                exchange_frac_dt = math.tanh(t / t_exch)
                if phase.routine == 'Gate open at sea':
                    saltmass_dt = exchange_frac_dt * (phase.salinity_sea - phase.salinity_lock_a)*lock_volume + saltmass_start
                else:
                    saltmass_dt = exchange_frac_dt * (phase.salinity_lake - phase.salinity_lock_a)*lock_volume + saltmass_start
                salinity_kgm3 = saltmass_dt / lock_volume
                lock_salinity_t.append(salinity_kgm3)
                lock_saltmass_t.append(saltmass_dt)
            time_index_lock_stop = time_index_lock_start + len(lock_saltmass_t)
            lock_chamber.salinity[time_index_lock_start-1] = phase.salinity_lock_start
            lock_chamber.saltmass[time_index_lock_start-1] = phase.saltmass_lock_start
            lock_chamber.salinity[time_index_lock_start:time_index_lock_stop] = lock_salinity_t
            lock_chamber.saltmass[time_index_lock_start:time_index_lock_stop] = lock_saltmass_t
            time_index_lock_final = np.abs(lock_chamber.time - phase.time_stop).argmin()
            lock_chamber.salinity[time_index_lock_final:] = phase.salinity_lock_c
            lock_chamber.saltmass[time_index_lock_final:] = phase.saltmass_lock_c
        if phase.routine in ['Levelling to sea', 'Levelling to lake']:
            time_index_lock_start = np.abs(lock_chamber.time - phase.time_start).argmin()
            time_index_lock_final = np.abs(lock_chamber.time - phase.time_stop).argmin()
            dts = time_index_lock_final - time_index_lock_start
            d_salinity_dts = (phase.salinity_lock_stop - phase.salinity_lock_start) / dts
            d_saltmass_dts = (phase.saltmass_lock_stop - phase.saltmass_lock_start) / dts
            t0 = time_index_lock_start
            for t in range(time_index_lock_start, time_index_lock_final+1):
                lock_chamber.salinity[t] = d_salinity_dts*(t-t0) + phase.salinity_lock_start
                lock_chamber.saltmass[t] = d_saltmass_dts*(t-t0) + phase.saltmass_lock_start


def salinity_psu_to_density(salinity_psu, temperature):
    """
    Parameters
    ----------
    salinity: salinity in kg/m3
    temperature: temperature in Celsius

    Returns
    -------
    density: density in kg/m3
    """

    a = (8.24493E-1 - 4.0899E-3 * temperature + 7.6438E-5 * temperature**2.0 -
         8.2467E-7 * temperature**3.0 + 5.3875E-9 * temperature**4.0)
    b = -5.72466E-3 + 1.0227E-4 * temperature - 1.6546E-6 * temperature**2.0
    c = 4.8314E-4

    rho_ref = (999.842594 + 6.793952E-2 * temperature - 9.095290E-3 * temperature**2.0 +
               1.001685E-4 * temperature**3.0 - 1.120083E-6 * temperature**4.0 +
               6.536332E-9 * temperature**5.0)

    return rho_ref + a * salinity_psu + b * salinity_psu**1.5 + c * salinity_psu**2.0


def salinity_kgm3_to_density(salinity_kgm3, temperature):
    salinity_psu = salinity_kgm3
    rho = 1000.0

    for _ in range(0,100):
        rho_new = salinity_psu_to_density(salinity_psu, temperature)
        salinity_psu = salinity_psu / rho_new * 1000.0
        if np.abs(rho_new - rho) <= 10**-9:
            return rho_new
        rho = rho_new;
    return rho_new;


def estimate_lock_capacity(lock_chamber):
    vessels = _get_vessels_that_passed_the_lock_chamber(lock_chamber)
    average_length = np.mean([vessel.L for vessel in vessels])
    n_max = lock_chamber.lock_length / average_length
    vessel_speed_outside_of_lock = vessels[0]._compute_velocity_on_edge(lock_chamber.edge)
    lock_length = lock_chamber.lock_length
    distance_last_ship_to_sail_in = lock_length/n_max/2
    distance_last_ship_to_sail_out = lock_length/n_max/2
    sailing_in_speeds = []
    sailing_out_speeds = []
    for vessel in vessels:
        # TODO: direction should be included as well as time (tidal component)
        sailing_in_speeds.append(_get_vessel_sailing_in_speed(lock_chamber, vessel, direction = 0))
        sailing_out_speeds.append(_get_vessel_sailing_out_speed(lock_chamber, vessel, direction = 0))
    sailing_in_speed = np.mean(sailing_in_speeds)
    sailing_out_speed = np.mean(sailing_out_speeds)

    # Part III, Ch3, Eq. 3.2 (NB: de helft van de looptime wordt hier effectief geimplementeerd door de sailing to lock te berekenen)
    sailing_distance_to_crossing_point = np.mean([
        lock_chamber.sailing_distance_to_crossing_point_A, lock_chamber.sailing_distance_to_crossing_point_B
        ])
    t_sailing_to_lock = sailing_distance_to_crossing_point / vessel_speed_outside_of_lock
    t_sailing_to_position = distance_last_ship_to_sail_in / sailing_in_speed
    T_entering = t_sailing_to_lock + \
                 np.max([(n_max - 1),0]) * lock_chamber.sailing_in_time_gap_through_gate.total_seconds() + \
                 t_sailing_to_position
    

    # Part III, Ch3, Eq. 3.3
    levelling_time = lock_chamber.levelling_time
    hydromanager = HydrodynamicDataManager()
    wlev_series_node_0 = hydromanager.get_station_data(lock_chamber.edge[0], 'Water level')
    wlev_series_node_1 = hydromanager.get_station_data(lock_chamber.edge[1], 'Water level')
    if len(wlev_series_node_0) and len(wlev_series_node_1):
        delta_h = np.abs(wlev_series_node_0 - wlev_series_node_1)
        bin_width = 0.05
        bins = np.arange(
            0,
            np.ceil(delta_h.max() / bin_width) * bin_width + bin_width,
            bin_width
        )
        frequency, bin_edges = np.histogram(delta_h, bins=bins)
        relative_frequency = frequency / len(delta_h)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        if callable(lock_chamber.levelling_time):
            levelling_times = np.array([
                lock_chamber.levelling_time(h) for h in bin_centers
            ])
        else:     
            levelling_times = np.array([
                calculate_levelling_time(
                    lock_chamber,
                    t_start = lock_chamber.env.simulation_start,
                    direction = 0,
                    H_A = 0,
                    H_B = h,
                    prediction = True,
                )[0] for h in bin_centers
            ])
        levelling_time = np.sum(
            relative_frequency * levelling_times
        )

    T_operation = lock_chamber.gate_closing_time + levelling_time + lock_chamber.gate_opening_time

    # Part III, Ch3, Eq. 3.4 (NB: de helft van de looptime wordt hier effectief geimplementeerd door de sailing out of lock te berekenen)
    t_sailing_out_of_lock = sailing_distance_to_crossing_point / vessel_speed_outside_of_lock
    t_sailing_to_crossing_point = distance_last_ship_to_sail_out / sailing_out_speed
    T_exiting = t_sailing_out_of_lock + \
                np.max([(n_max - 1),0]) * lock_chamber.sailing_out_time_gap_through_gate.total_seconds() + \
                t_sailing_to_crossing_point

    # Part III, Ch3, Eq. 3.1
    T_locking = T_entering + T_operation + T_exiting
    T_c = 2 * T_locking

    C_s = 2 * n_max / (T_c / 3600)

    intermediate_results = {
        'Number of vessels in lock': n_max,
        'Sailing distance from crossing point to first gate (first vessel)':
            sailing_distance_to_crossing_point,
        'Sailing speed from crossing point to first gate (first vessel)':
            vessel_speed_outside_of_lock,
        'Sailing time from crossing point to first gate (first vessel)':
            pd.Timedelta(seconds=round(t_sailing_to_lock)),
        'Time gap between vessels sailing in':
            pd.Timedelta(seconds=round(lock_chamber.sailing_in_time_gap_through_gate.total_seconds())),
        'Total time of vessels sailing in from first vessel until last vessel':
            pd.Timedelta(seconds=round((n_max-1)*lock_chamber.sailing_in_time_gap_through_gate.total_seconds())),
        'Distance from first lock gate to position in lock (last vessel)':
            distance_last_ship_to_sail_in,
        'Sailing-in speed in lock (last vessel)':
            sailing_in_speed,
        'Sailing time from first lock gate to position in lock (last vessel)':
            pd.Timedelta(seconds=round(t_sailing_to_position)),
        'Closing gate time': lock_chamber.gate_closing_time,
        'Levelling time': lock_chamber.levelling_time,
        'Opening gate time': lock_chamber.gate_opening_time,
        'Sailing distance from position in lock to second gate (first vessel)':
            sailing_distance_to_crossing_point,
        'Sailing-out speed in lock (first vessel)':
            sailing_out_speed,
        'Sailing time from position in lock to second gate (first vessel)':
            pd.Timedelta(seconds=round(t_sailing_out_of_lock)),
        'Time gap between vessels sailing out':
            pd.Timedelta(seconds=round(lock_chamber.sailing_out_time_gap_through_gate.total_seconds())),
        'Total time of vessels sailing out from first vessel until last vessel':
            pd.Timedelta(seconds=round((n_max - 1) * lock_chamber.sailing_out_time_gap_through_gate.total_seconds())),
        'Distance from second lock gate to crossing point (last vessel)':
            sailing_distance_to_crossing_point,
        'Sailing speed from second lock gate to crossing point (last vessel)':
            sailing_in_speed,
        'Sailing time from second lock gate to crossing point (last vessel)':
            pd.Timedelta(seconds=round(t_sailing_to_crossing_point)),
    }

    intermediate_results_summary = {
        'Cycle duration': pd.Timedelta(seconds=round(T_c)),
        'Entering time (%)': np.round(T_entering*2/T_c, 4)*100,
        'Operation time (%)': np.round(T_operation*2/T_c, 4)*100,
        'Exiting time (%)': np.round(T_exiting*2/T_c, 4)*100,
    }

    return C_s, pd.Series(intermediate_results_summary), pd.Series(intermediate_results)


def calculate_cycle_event_durations(Tc_df):
    if Tc_df.empty:
        return pd.Series(), pd.Series()

    # Convert all columns with durations to seconds. Select on 'timedelta' and not on 'timedelta64[ns]': since pandas 3 a
    # column of pd.Timedelta values has the resolution of its values (e.g. timedelta64[us]), which 'timedelta64[ns]' does
    # not select. The columns would stay Timedelta, and pd.to_timedelta(..., unit='s') below would warn about that.
    timedelta_columns = Tc_df.select_dtypes(include="timedelta").columns
    Tc_df[timedelta_columns] = Tc_df[timedelta_columns].apply(lambda col: col.dt.total_seconds().astype("int64"))

    Tc_df_down = Tc_df[Tc_df['Direction first operation'] == 1]
    Tc_df_up = Tc_df[Tc_df['Direction first operation'] == 0]
    total_loop_times_down = \
        Tc_df_down['Loop time start side'].sum() + Tc_df_up['Loop time opposing side'].sum()
    total_sailing_in_times_down = \
        Tc_df_down['Sailing-in time start side'].sum() + Tc_df_up['Sailing-in time opposing side'].sum()
    total_closing_door_times_down = \
        Tc_df_down['Closing gate time start side'].sum() + Tc_df_up['Closing gate time opposing side'].sum()
    total_levelling_times_to_up = \
        Tc_df_down['Levelling time to opposing side'].sum() + Tc_df_up['Levelling time to start side'].sum()
    total_opening_door_times_up = \
        Tc_df_down['Opening gate time opposing side'].sum() + Tc_df_up['Opening gate time start side'].sum()
    total_sailing_out_times_up = \
        Tc_df_down['Sailing-out time opposing side'].sum() + Tc_df_up['Sailing-out time start side'].sum()
    total_loop_times_up = \
        Tc_df_up['Loop time start side'].sum() + Tc_df_down['Loop time opposing side'].sum()
    total_sailing_in_times_up = \
        Tc_df_up['Sailing-in time start side'].sum() + Tc_df_down['Sailing-in time opposing side'].sum()
    total_closing_door_times_up = \
        Tc_df_up['Closing gate time start side'].sum() + Tc_df_down['Closing gate time opposing side'].sum()
    total_levelling_times_to_down = \
        Tc_df_up['Levelling time to opposing side'].sum() + Tc_df_down['Levelling time to start side'].sum()
    total_opening_door_times_down = \
        Tc_df_up['Opening gate time opposing side'].sum() + Tc_df_down['Opening gate time start side'].sum()
    total_sailing_out_times_down = \
        Tc_df_up['Sailing-out time opposing side'].sum() + Tc_df_down['Sailing-out time start side'].sum()
    loop_times_down = Tc_df_down['Loop time start side']
    sailing_in_times_down = Tc_df_down['Sailing-in time start side']
    closing_door_times_down = Tc_df_down['Closing gate time start side']
    levelling_times_down = Tc_df_down['Levelling time to opposing side']
    opening_door_times_down = Tc_df_down['Opening gate time opposing side']
    sailing_out_times_down = Tc_df_down['Sailing-out time opposing side']
    loop_times_up = Tc_df_up['Loop time start side']
    sailing_in_times_up = Tc_df_up['Sailing-in time start side']
    closing_door_times_up = Tc_df_up['Closing gate time start side']
    levelling_times_up = Tc_df_up['Levelling time to opposing side']
    opening_door_times_up = Tc_df_up['Opening gate time opposing side']
    sailing_out_times_up = Tc_df_up['Sailing-out time opposing side']
    total_cycle_time = Tc_df['Cycle duration'].sum()

    def timedelta_stat(series, stat="mean"):
        """Return a Timedelta, or NaT if no valid result exists."""
        if series.empty:
            return pd.NaT

        value = getattr(series, stat)()

        if pd.isna(value):
            return pd.NaT

        if isinstance(value, (pd.Timedelta, np.timedelta64)):
            return pd.Timedelta(seconds=round(pd.Timedelta(value).total_seconds()))

        return pd.Timedelta(seconds=round(value))

    def safe_fraction(numerator, denominator):
        """Calculate a percentage, returning NaN if undefined."""
        if pd.isna(denominator) or denominator == 0 or pd.isna(numerator):
            return np.nan

        return np.round(numerator / denominator * 100, 2)

    def safe_average(series):
        """Calculate a mean, returning NaN for empty or all-NaN Series."""
        value = series.mean()
        return np.nan if pd.isna(value) else value

    results = {
        'Number of cycles': int(np.floor(len(Tc_df_down))),
        'Number of vessels': timedelta_stat(Tc_df['Number of downstream vessels'], 'sum'),
        'Minimum cycle time': timedelta_stat(Tc_df['Cycle duration'], 'min'),
        'Average cycle time': timedelta_stat(Tc_df['Cycle duration'], 'mean'),
        'Maximum cycle time': timedelta_stat(Tc_df['Cycle duration'], 'max'),
        'Total cycle time': timedelta_stat(Tc_df['Cycle duration'], 'sum'),
        'Average duration loop time upstream':
            pd.to_timedelta(safe_average(loop_times_up), unit='s'),
        'Average fraction loop time upstream (%)':
            safe_fraction(total_loop_times_up, total_cycle_time),
        'Average duration sailing in time upstream':
            pd.to_timedelta(safe_average(sailing_in_times_up), unit='s'),
        'Average fraction sailing in time upstream (%)':
            safe_fraction(total_sailing_in_times_up, total_cycle_time),
        'Average duration gate closing time upstream':
            pd.to_timedelta(safe_average(closing_door_times_up), unit='s'),
        'Average fraction gate closing time upstream (%)':
            safe_fraction(total_closing_door_times_up, total_cycle_time),
        'Average duration levelling time to downstream':
            pd.to_timedelta(safe_average(levelling_times_up), unit='s'),
        'Average fraction levelling time to downstream (%)':
            safe_fraction(total_levelling_times_to_up, total_cycle_time),
        'Average duration gate opening time downstream':
            pd.to_timedelta(safe_average(opening_door_times_down), unit='s'),
        'Average fraction gate opening time downstream (%)':
            safe_fraction(total_opening_door_times_down, total_cycle_time),
        'Average duration sailing out time downstream':
            pd.to_timedelta(safe_average(sailing_out_times_down), unit='s'),
        'Average fraction sailing out time downstream (%)':
            safe_fraction(total_sailing_out_times_down, total_cycle_time),
        'Average duration loop time downstream':
            pd.to_timedelta(safe_average(loop_times_down), unit='s'),
        'Average fraction loop time downstream (%)':
            safe_fraction(total_loop_times_down, total_cycle_time),
        'Average duration sailing in time downstream':
            pd.to_timedelta(safe_average(sailing_in_times_down), unit='s'),
        'Average fraction sailing in time downstream (%)':
            safe_fraction(total_sailing_in_times_down, total_cycle_time),
        'Average duration gate closing time downstream':
            pd.to_timedelta(safe_average(closing_door_times_down), unit='s'),
        'Average fraction gate closing time downstream (%)':
            safe_fraction(total_closing_door_times_down, total_cycle_time),
        'Average duration levelling time downstream':
            pd.to_timedelta(safe_average(levelling_times_down), unit='s'),
        'Average fraction levelling time to upstream (%)':
            safe_fraction(total_levelling_times_to_down, total_cycle_time),
        'Average duration gate opening time upstream':
            pd.to_timedelta(safe_average(opening_door_times_up), unit='s'),
        'Average fraction gate opening time upstream (%)':
            safe_fraction(total_opening_door_times_up, total_cycle_time),
        'Average duration sailing out time upstream':
            pd.to_timedelta(safe_average(sailing_out_times_up), unit='s'),
        'Average fraction sailing out time upstream (%)':
            safe_fraction(total_sailing_out_times_up, total_cycle_time),
        'Cycle-averaged traffic intensity (I_s_avg)':
            safe_average(Tc_df['Intensity (I_s)']),
    }

    sailing_in = (results['Average fraction sailing in time downstream (%)'] +
                  results['Average fraction sailing in time upstream (%)'])
    sailing_out = (results['Average fraction sailing out time downstream (%)'] +
                   results['Average fraction sailing out time upstream (%)'])
    gate_movement = (results['Average fraction gate closing time downstream (%)'] +
                     results['Average fraction gate closing time upstream (%)'] +
                     results['Average fraction gate opening time downstream (%)'] +
                     results['Average fraction gate opening time upstream (%)'])
    levelling = (results['Average fraction levelling time to downstream (%)'] +
                 results['Average fraction levelling time to upstream (%)'])
    loop_time = (results['Average fraction loop time upstream (%)'] +
                 results['Average fraction loop time downstream (%)'])

    results_summary = {
        'Sailing in (%)': np.round(sailing_in,2),
        'Gate movements (%)': np.round(gate_movement,2),
        'Levelling (%)': np.round(levelling,2),
        'Sailing out (%)': np.round(sailing_out,2),
        'Loop time (%)': np.round(loop_time,2)}
    results_summary = dict(sorted(results_summary.items(), key=lambda item: item[1], reverse=True))

    return pd.Series(results), pd.Series(results_summary)


def calculate_lock_occupancy(lock_chamber):
    df_levelling = get_levelling_cycles(lock_chamber)
    vessels_per_cycle = get_vessels_per_cycle(lock_chamber)
    df_vessels = pd.DataFrame(vessels_per_cycle)
    occupancy_df = df_levelling[['leveling_start','leveling_stop']]
    lock_length = lock_chamber.lock_length
    occupancies = []
    nr_vessels = []
    lock_length_claimed = []
    vessel_by_id = dict(zip(lock_chamber.env.vessels["id"], lock_chamber.env.vessels["obj"]))
    for cycle_nr, cycle_info in df_levelling.iterrows():
        length_claimed = 0.
        for vessel_id in df_vessels[df_vessels.cycle_nr == cycle_nr]["vessel_id"]:
            vessel = vessel_by_id.get(vessel_id, None)
            if vessel is None:
                continue
            length_claimed += vessel.L
        occupancy = length_claimed/lock_length
        lock_length_claimed.extend([length_claimed])
        occupancies.extend([occupancy])
        nr_vessels.extend([len(df_vessels[df_vessels.cycle_nr == cycle_nr])])
    occupancy_df['Number of vessels'] = nr_vessels
    occupancy_df['Lock length'] = lock_length
    occupancy_df['Lock length claimed by vessels'] = lock_length_claimed
    occupancy_df['Lock occupancy'] = occupancies
    occupancy = np.round(np.mean(occupancies)*100,2)
    return occupancy, occupancy_df


def calculate_ic_ratio(lock_chamber, Tc_df):
    C_s, _, _ = estimate_lock_capacity(lock_chamber)
    I_s_avg = Tc_df['Intensity (I_s)'].sum()/len(Tc_df)
    return I_s_avg / C_s, C_s


def calculate_saltwater_intrusion(lock_chamber, ZSF_results = None):
    if not lock_chamber.has_salinity:
        return {}, {}
    if ZSF_results is None:
        ZSF_results = lock_chamber.ZSF_results
    saltwater_intrusion = -1 * ZSF_results.mass_transport_lake.sum()
    duration = (ZSF_results.time_stop.iloc[-1] - ZSF_results.time_start.iloc[0]).total_seconds()
    saltwater_intrusion_flux = saltwater_intrusion / duration
    water_volume_lost = ZSF_results.volume_to_lake.sum() - ZSF_results.volume_from_lake.sum()
    saltwater_inrusion_results = {}
    saltwater_inrusion_results['saltwater_intrusion'] = saltwater_intrusion
    saltwater_inrusion_results['saltwater_intrusion_flux'] = saltwater_intrusion_flux
    saltwater_inrusion_results['water_volume_lost'] = -1*water_volume_lost
    saltwater_inrusion_results['water_outflow'] = -1*water_volume_lost/duration

    saltwater_intrusion_tot = 0
    for index, mass_transport in enumerate([ZSF_results.mass_transport_lake_b,
                                            ZSF_results.mass_transport_lake_c]):
        mass_transport = -1*mass_transport[mass_transport < 0]
        saltwater_intrusion_tot += mass_transport.sum()
    levelling_mask = ZSF_results.routine.str.contains('Levelling')
    mass_transport_levelling_events = ZSF_results[levelling_mask].mass_transport_lake.copy()
    saltwater_intrusion_tot += -1 * mass_transport_levelling_events[mass_transport_levelling_events < 0].sum()
    for index, mass_transport in enumerate([ZSF_results.mass_transport_lake_b,
                                            ZSF_results.mass_transport_lake_c]):
        mass_transport = -1 * mass_transport[mass_transport < 0]
        if index == 0:
            saltwater_intrusion_due_to_exchange_current = mass_transport.sum() / saltwater_intrusion_tot

        elif index == 1:
            saltwater_intrusion_due_to_outbound_vessels = mass_transport.sum() / saltwater_intrusion_tot
    mass_transport_levelling_events = -1*mass_transport_levelling_events[mass_transport_levelling_events < 0]
    saltwater_intrusion_due_to_levelling = mass_transport_levelling_events.sum() / saltwater_intrusion_tot
    saltwater_intrusion_causes = {
        'Exchange current (%)': np.round(saltwater_intrusion_due_to_exchange_current*100, 1),
        'Outbound vessels (%)': np.round(saltwater_intrusion_due_to_outbound_vessels*100, 1),
        'Levelling (%)': np.round(saltwater_intrusion_due_to_levelling*100, 1),
    }
    saltwater_intrusion_causes_sorted = dict(
        sorted(
            saltwater_intrusion_causes.items(),
            key=lambda item: item[1],
            reverse=True
        )
    )
    return saltwater_inrusion_results, saltwater_intrusion_causes_sorted


def calculate_lock_velocity(
    lock_chamber,
    vessel,
    C_M=0.98,
    k_blockage=1.5,
    lateral_clearance_ref=1.0,
    v_squat_max=None,
):
    #TODO: this is a non-science based formula to account for different sailing in times for vessels

    # 1. Blockage ratio
    A_ship = vessel.B * vessel.T * C_M
    A_lock = lock_chamber.lock_width * lock_chamber.lock_depth
    beta = A_ship / A_lock

    # 2. Relative lateral clearance
    r_w = (lock_chamber.lock_width - vessel.B) / (2 * vessel.B)

    # 3. Correction factors
    f_blockage = np.exp(-k_blockage * beta)

    f_width = min(
        1.0,
        r_w / lateral_clearance_ref
    )

    # 4. Preliminary velocity
    velocity = vessel.v * f_blockage * f_width

    # 5. Limit velocity based on squat
    if v_squat_max is not None:
        velocity = min(velocity, v_squat_max)

    return velocity