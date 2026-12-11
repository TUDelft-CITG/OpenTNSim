"""This is the lock module as part of the OpenTNSim package. See the locking examples in the book for detailed descriptions."""

import functools
import math
import networkx as nx
import numpy as np
import pandas as pd
import simpy

from opentnsim.core import HasResource, Identifiable, Log, Movable, SimpyObject, Locatable, VesselProperties, ExtraMetadata
from opentnsim.graph.calculations import calculate_location_over_edges, calculate_distance_along_geometry_to_nodes_of_edge
from opentnsim.graph.mixins import OnEdge
from opentnsim.graph.utils import (
    check_if_geometry_is_aligned_with_edge,
    get_edges_at_a_distance,
    find_closest_node_of_edge_to_target_edge,
)
from opentnsim.lock.calculations import calculate_sailing_time_to_waiting_area
from opentnsim.lock.mixins.master import IsLockMaster
from opentnsim.lock.utils import (
    _get_vessel_sailing_speed_in_lock,
    _get_vessel_sailing_speed_out_lock,
    _get_vessel_sailing_in_speed,
    _get_vessel_sailing_out_speed,
    _get_lock_gate_position,
    _get_distance_to_lock,
    _get_lock_object_on_registration_node,
    _get_upcoming_lock_complexes,
    check_all_paths_through_registration,
    check_lock_complex_geometry,
)
from opentnsim.core.utils import inherit_docstring


@inherit_docstring
class LockComplexTraversable(Movable, Identifiable, VesselProperties, ExtraMetadata):
    """Mixin class: Something that passes a lock complex (i.e., can be added to a vessel-object)

    Pre-requisites
    --------------
    arrival_time:
        the vessel should have an arrival_time in its metadata


    Attributes
    -----------
    register_to_lock_master: generator
        vessel requests registration of itself to the lock master of the lock complex (for short-term planning)
    sail_to_waiting_area: generator
        the event of sailing towards the vessel's first to be encountered waiting area of the lock complex
    """

    def __init__(self, *args, **kwargs):
        """
        Initialization
        """
        super().__init__(*args, **kwargs)

        # Add attributes to the vessels movable functions
        self.on_pass_node_functions.append(self.register_to_lock_master)
        self.registered_to_lock = False
        graph = self.env.graph
        self.overruled_speed = pd.DataFrame(
            data=[], columns=["speed"],
            index=pd.MultiIndex.from_arrays([[], []], names=("node_start", "node_stop"))
        )
        if isinstance(graph, nx.MultiGraph) or isinstance(graph, nx.MultiDiGraph):
            self.overruled_speed = pd.DataFrame(
                data=[], columns=["speed"],
                index=pd.MultiIndex.from_arrays([[], [], []], names=("node_start", "node_stop", 'k'))
            )

        self.has_registered = False


    def register_to_lock_master(self, origin):
        """
        Request lock master to register when vessel reaches a registration node of a lock complex object

        Parameters
        ----------
        origin : str
            node name (that has to be in the graph) on which the vessel is currently starting to navigate an edge

        Yields
        ------
        Request to the lock complex master to register the vessel
        """

        # find the lock complex object that is associated with the registration node
        lock_complexes = _get_lock_object_on_registration_node(self.env.graph, origin)
        upcoming_lock_complexes = _get_upcoming_lock_complexes(self)
        for lock_complex in lock_complexes:
            for upcoming_lock_complex in upcoming_lock_complexes.values():
                if upcoming_lock_complex == lock_complex:
                    yield from lock_complex.register_vessel(self)


    def sail_to_waiting_area(self, edge, waiting_area, lock_chamber):
        """
        Vessel sails to the waiting area

        Parameters
        ----------
        origin : str
            node name (that has to be in the graph) on which the vessel is currently sailing, to navigate an edge
        destination : str
            node name (that has to be in the graph) on which the vessel is currently sailing to, to navigate an edge (should form an edge with the origin)

        Yields
        ------

        """
        # determine which part of the route we still need to consider: if the route does not pass the lock complex, then skip function (vessel should not interact with the lock complex)
        route_to_come = self.route_ahead
        if len(route_to_come) <= 1:
            return

        # if the origin of the vessel has not reached the waiting area edge, then skip this function
        if 'Waiting area' not in self.env.graph.edges[edge].keys():
            return

        waiting_areas_on_edge = self.env.graph.edges[edge]['Waiting area']
        waiting_area_found = False
        for waiting_area_on_edge in waiting_areas_on_edge:
            if waiting_area == waiting_area_on_edge:
                waiting_area_found = True
                break

        if not waiting_area_found:
            return

        # calculate the sailing duration left to the waiting area
        sailing_time_to_waiting_area, sailing_distance_to_waiting_area, vessel_speed = calculate_sailing_time_to_waiting_area(waiting_area, self)
        sailing_time_to_waiting_area = sailing_time_to_waiting_area.total_seconds()

        # if there is still sailing time left to the waiting area then continue sailing and log this process (here the locking module takes over the function of the movable)
        had_sailing_time = False
        if sailing_time_to_waiting_area:
            had_sailing_time = True
            self.log_entry_v0("Sailing to waiting area start", self.env.now, self.distance, self.logbook[-1]['Geometry'],)

        # the sailing process can be interrupted, as vessel can be subject to changes in its speed, then the remaining sailing time is determined and continued with the changed speed -> when sailing to the waiting area has been completed: log the process
        while sailing_time_to_waiting_area:
            start_sailing = self.env.now
            try:
                yield self.env.timeout(sailing_time_to_waiting_area)
                sailing_time_to_waiting_area = 0.
            except simpy.Interrupt as e:
                sailing_time_to_waiting_area -= self.env.now - start_sailing
                remaining_sailing_distance = vessel_speed * sailing_time_to_waiting_area
                sailing_time_to_waiting_area = remaining_sailing_distance / self.current_speed
                start_sailing = self.env.now
        
        self.distance += sailing_distance_to_waiting_area
        if had_sailing_time:
            self.log_entry_v0("Sailing to waiting area stop", self.env.now, self.distance, waiting_area.geometry)

        yield from self.request_to_pass_waiting_area(lock_chamber, waiting_area)


    def request_to_pass_waiting_area(self, lock_chamber, waiting_area):
        yield from lock_chamber.allow_vessel_to_pass_waiting_area(self, lock_chamber, waiting_area)


    def sail_to_lock_chamber(self, lock_chamber, waiting_area, direction):
        # determines the geometry objects of the lock based on the direction of the vessel TODO: function?
        distance_to_lock = _get_distance_to_lock(lock_chamber, direction)
        lock_gate_position = _get_lock_gate_position(lock_chamber, direction)

        # correct the distance to the lock gate if the vessel is in the waiting area, located at the same edge of the lock
        rev_waiting_area_edge = (waiting_area.edge[1], waiting_area.edge[0]) + waiting_area.edge[2:]
        if waiting_area.edge == lock_chamber.edge or rev_waiting_area_edge == lock_chamber.edge:
            distance_to_lock -= waiting_area.distance_from_edge_start
        # log the start of sailing to the lock gate
        last_position_vessel = self.logbook[-1]["Geometry"]
        self.log_entry_v0("Sailing to first lock gate start", self.env.now, self.distance, last_position_vessel,)

        # let vessel sail to the lock gate
        current_time = self.env.now
        vessel_speed = _get_vessel_sailing_in_speed(lock_chamber, self, direction)
        remaining_sailing_time = distance_to_lock / vessel_speed
        while remaining_sailing_time > 0:
            try:
                yield self.env.timeout(remaining_sailing_time)
                remaining_sailing_time = 0
            except simpy.Interrupt as e:
                remaining_sailing_time -= self.env.now - current_time
                remaining_sailing_distance = vessel_speed * remaining_sailing_time
                remaining_sailing_time = remaining_sailing_distance / self.current_speed
                current_time = self.env.now

        self.distance += distance_to_lock
        # vessel entering now the lock -> delete the overruled speeds imposed on the vessel
        self.overruled_speed = self.overruled_speed.iloc[0:0]

        # log the stop of sailing to the lock gate
        self.log_entry_v0("Sailing to first lock gate stop", self.env.now, self.distance, lock_gate_position, )


    def sail_to_position_in_lock_chamber(self, lock_chamber, direction):
        lock_gate_position = _get_lock_gate_position(lock_chamber, direction)
        edge = lock_chamber.edge
        if direction:
            edge = lock_chamber.edge_reversed
        if not lock_chamber.aligned:
            edge = (edge[1], edge[0]) + edge[2:]

        # log the start of sailing to the position within the lock chamber
        self.log_entry_v0("Sailing to position in lock start", self.env.now, self.distance, lock_gate_position, )

        # determine position in the lock chamber and distance to sail to this location
        self.distance_position_from_first_lock_gate = lock_chamber.length.level + 0.5 * self.L
        if not direction:
            distance_to_position_in_lock = lock_chamber.distance_from_start_node_to_lock_gate_A + \
                                           self.distance_position_from_first_lock_gate
        else:
            distance_to_position_in_lock = lock_chamber.distance_from_end_node_to_lock_gate_B + \
                                           self.distance_position_from_first_lock_gate
            
        self.position_in_lock = calculate_location_over_edges(
            self.env.graph, edge, distance_to_position_in_lock, crs_m=lock_chamber.crs_m)

        # let vessel sail to the assigned location in the lock chamber
        vessel_speed = _get_vessel_sailing_speed_in_lock(lock_chamber, self, direction)
        remaining_sailing_time = self.distance_position_from_first_lock_gate / vessel_speed
        start_sailing = self.env.now
        while remaining_sailing_time > 0:
            try:
                yield self.env.timeout(remaining_sailing_time)
                remaining_sailing_time = 0
            except simpy.Interrupt as e:
                remaining_sailing_time -= self.env.now - start_sailing
                start_sailing = self.env.now
        self.distance += self.distance_position_from_first_lock_gate

        # log the stop of the sailing event to the assigned location in the lock chamber
        self.log_entry_v0("Sailing to position in lock stop", self.env.now, self.distance, self.position_in_lock, )


    def sail_out_of_lock_chamber(self, lock_chamber, direction):
        # log that the vessel can start sailing out of the lock (up to the lock gate)
        self.log_entry_v0("Sailing to second lock gate start", self.env.now, self.distance, self.position_in_lock,)

        # determines the distance from the vessel to the lock gate that have to be passed
        lock_gate_position = _get_lock_gate_position(lock_chamber, 1 - direction)
        distance_in_lock_from_position = lock_chamber.lock_length - self.distance_position_from_first_lock_gate

        # determine the process of sailing to the lock gate that have to be passed (distance to these gate divided by the sailing out speed of the vessel)
        vessel_speed = _get_vessel_sailing_speed_out_lock(lock_chamber, self, direction)
        sailing_out_time = distance_in_lock_from_position / vessel_speed
        sailing_out_start = self.env.now
        while sailing_out_time:
            try:
                yield self.env.timeout(sailing_out_time)
                sailing_out_time = 0
            except simpy.Interrupt as e:
                sailing_out_time -= self.env.now - sailing_out_start
                sailing_out_start = self.env.now

        self.distance += distance_in_lock_from_position
        # log that the vessel can stops sailing out of the lock (up to the lock gate)
        self.log_entry_v0("Sailing to second lock gate stop", self.env.now, self.distance, lock_gate_position,)


    def leave_lock_complex(self, lock_chamber, direction):
        # determines the geometry objects of the lock based on the direction of the vessel TODO: function?
        edge_length = lock_chamber.env.graph.edges[lock_chamber.edge]['length_m']
        if not direction:
            lock_chamber_edge = lock_chamber.edge
            lock_gate_position = lock_chamber.gate_B.geometry
            distance_to_crossing_point = lock_chamber.sailing_distance_to_crossing_point_B
            distance_on_lock_edge = lock_chamber.distance_from_end_node_to_lock_gate_B
        else:
            lock_chamber_edge = (lock_chamber.edge[1], lock_chamber.edge[0]) + lock_chamber.edge[2:]
            lock_gate_position = lock_chamber.gate_A.geometry
            distance_to_crossing_point = lock_chamber.sailing_distance_to_crossing_point_A
            distance_on_lock_edge = lock_chamber.distance_from_start_node_to_lock_gate_A

        if not lock_chamber.aligned:
            lock_chamber_edge = (lock_chamber_edge[1], lock_chamber_edge[0]) + lock_chamber_edge[2:]
        
        if self.current_edge == lock_chamber_edge:
            start_geom = lock_gate_position
            distance_on_edge = distance_on_lock_edge
            distance_to_be_sailed = distance_to_crossing_point
        else:
            start_geom = self.env.graph.nodes[self.current_node]["geometry"]
            distance_on_edge = self.env.graph.edges[self.current_edge]['length_m']
            lock_edge_route_index = self.edge_route.index(lock_chamber_edge)
            current_edge_route_index = self.edge_route.index(self.current_edge)
            edge_route_sailed_from_lock_gate = self.edge_route[(lock_edge_route_index+1):current_edge_route_index]
            distance_sailed_from_lock_gate = calculate_distance_along_geometry_to_nodes_of_edge(self.env.graph, None, None, edge_route_sailed_from_lock_gate)
            distance_sailed_from_lock_gate += distance_on_lock_edge
            distance_to_be_sailed = distance_to_crossing_point - distance_sailed_from_lock_gate
        
        remaining_distance = np.min([distance_on_edge, distance_to_be_sailed])
        if distance_on_edge < distance_to_be_sailed:
            if not hasattr(self, 'leaving_lock_complex'):
                self.leaving_lock_complex = True
                allow_vessel_to_sail_out_of_lock = functools.partial(lock_chamber.allow_vessel_to_sail_out_of_lock, vessel=self, direction=direction)
                self.on_pass_edge_functions.append(allow_vessel_to_sail_out_of_lock)
            stop_geom = self.env.graph.nodes[self.current_edge[1]]["geometry"]
            self.distance_left_on_edge = 0
        else:
            remove_functions = [lock_chamber.allow_vessel_to_sail_out_of_lock]
            remove_on_pass_edge_functions = []
            for index, function in enumerate(self.on_pass_edge_functions):
                if isinstance(function, functools.partial):
                    if function.func in remove_functions:
                        remove_on_pass_edge_functions.append(function)
                elif function in remove_functions:
                    remove_on_pass_edge_functions.append(function)
            for function in remove_on_pass_edge_functions:
                self.on_pass_edge_functions.remove(function)
            if hasattr(self, 'leaving_lock_complex'):
                delattr(self, 'leaving_lock_complex')
                
            distance_left_on_edge = distance_on_edge - distance_to_be_sailed
            self.distance_left_on_edge = distance_left_on_edge
            if lock_chamber_edge == lock_chamber.edge:
                distance_left_on_edge = edge_length - distance_left_on_edge
            stop_geom = calculate_location_over_edges(self.env.graph, lock_chamber.edge, distance_left_on_edge, crs_m = lock_chamber.crs_m)
            
        # log that sailing out of the lock complex is starting
        self.log_entry_v0("Sailing to lock complex exit start", self.env.now, self.distance, start_geom)

        # let the vessel sail to the end of the lock complex
        vessel_speed = _get_vessel_sailing_out_speed(lock_chamber, self, direction)
        sailing_out_time = remaining_distance / vessel_speed
        sailing_out_start = self.env.now
        while sailing_out_time:
            try:
                yield self.env.timeout(sailing_out_time)
                sailing_out_time = 0
            except simpy.Interrupt as e:
                sailing_out_time -= self.env.now - sailing_out_start
                remaining_sailing_distance = vessel_speed * sailing_out_time
                sailing_out_time = remaining_sailing_distance / self.current_speed
                sailing_out_start = self.env.now
        self.distance += remaining_distance

        # log that sailing out of the lock complex is stopping and set that no distance has to be sailed along the edge (vessel is at end of lock complex)
        self.log_entry_v0("Sailing to lock complex exit stop", self.env.now, self.distance, stop_geom, )


@inherit_docstring
class IsLockWaitingArea(HasResource, OnEdge, Locatable, Identifiable, Log):
    """Mixin class: lock complex has waiting area object:

    creates a waiting area with a waiting_area resource which is requested when a vessels wants to enter the area with limited capacity

    Attributes
    ----------
    waiting_area : simpy.PriorityResource
        the waiting area resource with a certain capacity
    location : Location
        the location of the waiting area on the edge

    """

    def __init__(
            self,
            edge=None,
            lock_chamber=None,
            distance_from_lock_gate_A=None,
            distance_from_lock_gate_B=None,
            distance_from_edge_start=None,
            geometry = None,
            capacity = math.inf,
            orientation = None,
            crs_m = None,
            *args,
            **kwargs,
    ):
        """Initialization"""
        if edge is None and distance_from_edge_start is None and distance_from_lock_gate_A is None and distance_from_lock_gate_B is None and geometry is None and lock_chamber is None:
            raise ValueError("Waiting area does not have any input to determine its location.")
        elif edge is not None and distance_from_edge_start is None:
            raise ValueError("Waiting area does have an edge, but not an distance_from_edge_start.")
        elif edge is None and distance_from_edge_start is not None:
            raise ValueError("Waiting area does have a distance_from_edge_start, but not an edge.")
        elif lock_chamber is not None and distance_from_lock_gate_A is None and distance_from_lock_gate_B is None:
            raise ValueError("Waiting area is attached to a lock_chamber, but does not have a distance to a lock gate.")
        elif lock_chamber is None and (distance_from_lock_gate_A is not None or distance_from_lock_gate_B is not None):
            raise ValueError("Waiting area is not attached to a lock chamber, but has a distance to a lock gate.")
        elif (distance_from_lock_gate_A is not None or distance_from_lock_gate_B is not None) and distance_from_edge_start is not None:
            raise ValueError("Multiple distances are defined that can be conflicting, please only specify one distance")

        if crs_m is None:
            if lock_chamber is not None:
                crs_m = lock_chamber.crs_m
            else:
                crs_m = 'EPSG:4087'

        if not lock_chamber is None:
            lock_edge = lock_chamber.edge
            if not lock_chamber.aligned:
                lock_edge = lock_chamber.edge[1], lock_chamber.edge[0] 

        if distance_from_lock_gate_A is not None:
            distance_from_start_node_to_lock_gate_A = lock_chamber.distance_from_start_node_to_lock_gate_A
            if distance_from_lock_gate_A <= distance_from_start_node_to_lock_gate_A:
                edge = lock_chamber.edge
            else:
                remaining_distance = distance_from_lock_gate_A - distance_from_start_node_to_lock_gate_A
                edges = get_edges_at_a_distance(lock_chamber.env.graph, lock_edge[0], lock_edge[1], remaining_distance)
                if len(edges) != 1:
                    raise ValueError("There are multiple edges at the defined distance from the lock gate: set an edge and distance_from_edge_start.")
                edge = edges[0]

        if distance_from_lock_gate_B is not None:
            distance_from_start_node_to_lock_gate_B = lock_chamber.distance_from_end_node_to_lock_gate_B
            if distance_from_lock_gate_B <= distance_from_start_node_to_lock_gate_B:
                edge = lock_chamber.edge
            else:
                remaining_distance = distance_from_lock_gate_B - distance_from_start_node_to_lock_gate_B
                edges = get_edges_at_a_distance(lock_chamber.env.graph, lock_edge[1], lock_edge[0], remaining_distance)
                if len(edges) != 1:
                    raise ValueError("There are multiple edges at the defined distance from the lock gate: set an edge and distance_from_edge_start.")
                edge = edges[0]

        super().__init__(edge=edge, geometry=geometry, nr_resources=capacity, *args, **kwargs)

        edge_length = self.env.graph.edges[edge]["length_m"]
        if lock_chamber is not None:
            lock_edge_aligned = check_if_geometry_is_aligned_with_edge(lock_chamber.env.graph, lock_chamber.edge)
            waiting_area_edge_aligned = check_if_geometry_is_aligned_with_edge(lock_chamber.env.graph, self.edge)
            node_closest_to_lock_edge = find_closest_node_of_edge_to_target_edge(lock_chamber.env.graph, edge, lock_edge)
            lock_edge_node_closest_to_waiting_area = find_closest_node_of_edge_to_target_edge(lock_chamber.env.graph, lock_edge, edge)               

        if distance_from_edge_start is not None:
            self.distance_from_edge_start = distance_from_edge_start
            if orientation is None:
                raise ValueError("You should specify the orientation of the waiting area")
            self.orientation = orientation

        elif distance_from_lock_gate_A is not None:
            edge_start, edge_stop = edge[:2]
            edge_rev = (edge_stop, edge_start) + edge[2:]
            self.orientation = 0
            if edge == lock_chamber.edge or edge_rev == lock_chamber.edge:
                distance_from_edge_start = lock_chamber.distance_from_start_node_to_lock_gate_A - distance_from_lock_gate_A
                if not lock_edge_aligned:
                    self.edge = edge_rev
            else:
                length = calculate_distance_along_geometry_to_nodes_of_edge(lock_chamber.env.graph, lock_edge_node_closest_to_waiting_area, node_closest_to_lock_edge)
                remaining_length = distance_from_lock_gate_A - length - distance_from_start_node_to_lock_gate_A
                distance_from_edge_start = remaining_length
                self.distance_from_edge_start = distance_from_edge_start
                if node_closest_to_lock_edge == edge[0]:
                    distance_from_edge_start = edge_length - remaining_length
                if not waiting_area_edge_aligned:
                    self.edge = edge_rev
                else:
                    distance_from_edge_start = edge_length - distance_from_edge_start
            self.distance_from_edge_start = distance_from_edge_start
            
        elif distance_from_lock_gate_B is not None:
            edge_start, edge_stop = edge[:2]
            edge_rev = (edge_stop, edge_start) + edge[2:]
            self.orientation = 1
            if edge == lock_chamber.edge or edge_rev == lock_chamber.edge:
                distance_from_edge_start = lock_chamber.distance_from_end_node_to_lock_gate_B - distance_from_lock_gate_B
                if lock_edge_aligned:
                    self.edge = edge_rev
            else:
                length = calculate_distance_along_geometry_to_nodes_of_edge(lock_chamber.env.graph, lock_edge_node_closest_to_waiting_area, node_closest_to_lock_edge)
                remaining_length = distance_from_lock_gate_B - length - distance_from_start_node_to_lock_gate_B
                distance_from_edge_start = remaining_length
                self.distance_from_edge_start = distance_from_edge_start
                if node_closest_to_lock_edge != edge[0]:
                    distance_from_edge_start = edge_length - remaining_length
                if not waiting_area_edge_aligned:
                    self.edge = edge_rev
                    distance_from_edge_start = edge_length - distance_from_edge_start

        self.distance_from_edge_start = distance_from_edge_start
        self.distance_waiting_area_to_end_edge = edge_length - self.distance_from_edge_start

        if geometry is None:
            self.geometry = calculate_location_over_edges(self.env.graph, self.edge, distance_from_edge_start, crs_m=crs_m)
        if 'Waiting area' not in self.env.graph.edges[self.edge].keys():
            self.env.graph.edges[self.edge]['Waiting area'] = [self]
        elif self not in self.env.graph.edges[self.edge]['Waiting area']:
            self.env.graph.edges[self.edge]['Waiting area'].append(self)
            

@inherit_docstring
class IsLockComplex(SimpyObject, Identifiable, IsLockMaster):
    """Mixin-class: a lock complex object"""

    def __init__(self,
                 lock_chambers,                                 #
                 waiting_areas,                                 #
                 registration_nodes,                            #
                 lineup_areas = None,                           #
                 *args,
                 **kwargs):

        """Initialization"""
        self.registration_nodes = registration_nodes
        self.lock_chambers = {}
        if isinstance(lock_chambers, dict):
            lock_chambers = list(lock_chambers.values())
        elif not isinstance(lock_chambers, list):
            raise ValueError("The lock chambers of a lock complex should be provided as a dictionary of lock chamber objects.")
        if isinstance(waiting_areas, dict):
            waiting_areas = list(waiting_areas.values())
        elif not isinstance(waiting_areas, list):
            raise ValueError("The waiting areas of a lock complex should be provided as a dictionary of waiting area objects.")
        if isinstance(lineup_areas, dict):
            lineup_areas = list(lineup_areas.values())
        elif lineup_areas is None:
            lineup_areas = []
        elif not isinstance(lineup_areas, list):
            raise ValueError("The lineup areas of a lock complex should be provided as a dictionary of lineup area objects.")
        
        for lock_chamber in lock_chambers:
            self.lock_chambers[lock_chamber.name] = lock_chamber
            lock_chamber.lock_complex = self
        self.waiting_areas = {}
        for waiting_area in waiting_areas:
            self.waiting_areas[waiting_area.name] = waiting_area
            waiting_area.lock_complex = self
        self.lineup_areas = {}
        for lineup_area in lineup_areas:
            self.lineup_areas[lineup_area.name] = lineup_area
            lineup_area.lock_complex = self
        super().__init__(lock_complex=self, *args, **kwargs)

        for registration_node in self.registration_nodes:
            if 'Lock_registration_node' not in self.env.graph.nodes[registration_node]:
                self.env.graph.nodes[registration_node]['Lock_registration_node'] = [self]
            elif self not in self.env.graph.nodes[registration_node]['Lock_registration_node']:
                self.env.graph.nodes[registration_node]['Lock_registration_node'].append(self)

        # checks
        check_lock_complex_geometry(self)
        check_all_paths_through_registration(self)
