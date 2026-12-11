"""
Mixin classes for movable objects.

The following classes are provided:
- Movable
- ContainerDependentMovable
"""

# package(s) for documentation, debugging, saving and loading
import logging
import warnings
import deprecated
from typing import Union

# math packages
import pandas as pd
import numpy as np
import math

# spatial libraries
import pyproj
import networkx as nx
import simpy

# time packages
import datetime

# use OpenCLSim objects for core objects (identifiable is imported for later use)
import opentnsim.energy.strategy
from openclsim.core import SimpyObject, Locatable, Log, LogState, Identifiable
from opentnsim.core import HasContainer
from opentnsim.energy.mixins import ConsumesEnergy
from opentnsim.graph.utils import (
    get_length_of_edge, 
    node_path_to_edge_path, 
    get_shortest_route,
    check_if_route_is_suitable,
    validate_route,
)

# get logger
logger = logging.getLogger(__name__)


class Routable(SimpyObject):
    """Mixin for an object travelling between two network nodes."""
    __parameter_requirements__ = [
        ("route",),
        ("origin", "destination"),
    ]

    def __init__(
        self,
        origin = None,
        destination = None,
        route = None,
        routing_strategy = 'shortest_route',
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        if not hasattr(self.env, 'graph'):
            raise AssertionError(f"Environment has no graph.")

        has_route = route is not None
        has_endpoints = origin is not None and destination is not None

        if not has_route and not has_endpoints:
            raise ValueError(
                "Provide either 'route' or both 'origin' and 'destination'."
            )

        if has_route and (origin is not None or destination is not None):
            raise ValueError(
                "Provide either 'route' or 'origin' and 'destination', not both."
            )

        self.route = route
        if has_route and route == []:
            return

        if has_route:
            self.origin = route[0]
            self.destination = route[-1]
        else:
            self.origin = origin
            self.destination = destination

        self.routing_strategy = routing_strategy
        self.edge_route = None
        self.position_on_route = 0

        if self.origin not in self.env.graph:
            raise ValueError(f"Origin not in env.graph.")
        
        if self.destination not in self.env.graph:
            raise ValueError(f"Destination not in env.graph.")

        # Generate route during initialization
        if route is None:
            self.route = self.set_route()
        else:
            route_exists = validate_route(self.env.graph, self.route)
            if not route_exists:
                raise ValueError(f"Route does not exist.")
            route_suitable = check_if_route_is_suitable(self, self.route)
            if not route_suitable:
                raise ValueError(f"Route impossible for vessel.")
            
        self.edge_route = node_path_to_edge_path(self.env.graph, self.route)
        self.check_attributes(self.env.graph)


    def set_route(self):

        if self.routing_strategy == 'shortest_route':
            route = get_shortest_route(
                graph = self.graph,
                origin = self.origin,
                destination = self.destination,
                vessel = self,
            )

        else:
            raise ValueError(f"Unknown routing strategy: {self.routing_strategy!r}")

        return route

    def check_attributes(self, graph):
        if not self.route:
            raise ValueError("Routable requires a non-empty route.")

        if not all(node in graph.nodes for node in self.route):
            raise ValueError("Route contains nodes not present in the graph.")

        if self.route[0] != self.origin or self.route[-1] != self.destination:
            raise ValueError("Route endpoints do not match origin and destination.")


    @property
    def graph(self):
        """
        Return the graph of the underlying environment.

        If it's multigraph cast to corresponding type
        If you want the multidigraph use the HasMultiGraph mixin

        """
        graph = None
        if hasattr(self.env, "graph"):
            graph = self.env.graph
        else:
            raise ValueError("Routable expects .graph to be present on env")
        return graph


@deprecated.deprecated(reason="Use Routable instead of Routeable")
class Routeable(Routable):
    """Old name for Mixin class: renamed to Routable."""


class Movable(Identifiable, Locatable, Routable, Log):
    """Mixin class: Something can move.

    Used for object that can move with a fixed speed

    Parameters
    ----------
    v: float
        speed of the object (in m/s)
    geometry: shapely.geometry.Point
        passed to Locatable. point used to track its current location
    node: str, optional
        passed to Locatable,
    route: list
        passed to Routable,

    Attributes
    ----------
    v: float
        speed of the object (in m/s)
    on_pass_edge_functions: list
        list of functions to call when passing an edge
    on_pass_node_functions: list
        list of functions to call when passing a node
    wsg84: pyproj.Geod
        used for distance computation
    req: simpy.Resource request
        resource request for passing nodes and edges. saved for using resources over various nodes and edges.
    resource: simpy.Resource
        resource used for passing nodes and edges. saved for using resources over various nodes and edges.

    Notes
    -----
    This class can handle a basic graph in env.graph. This will result in a simple simulation.

    The class can also handle more complex simulations. For this, extra information is needed in the graph, such as:
    - Resources on nodes and edges, which can be requested and released.
        - Resources on nodes are saved in env.graph.nodes[node]["Resources"]
        - Resources on edges are saved in env.graph.edges[origin, destination]["Resources"].
        - Several edges and nodes can have the same resource, which is usefull when a segment can only be used by one vessel at a time.
        - When using a digraph, make sure to assign the same resource to both directions of the edge.
    - Current on edges, which can be used to compute the speed of the vessel.
        - Current on edges is saved in env.graph.edges[origin, destination]["Current"].
        - Current can only be used in a directed graph (DiGraph).
        - Current is positive in the direction of the edge, and negative in the opposite direction.
        - Make sure to assign current to both directions of the edge in a digraph. (the negative and positive current)
    - Power information, which can be used to compute the speed of the vessel.
        - self must be a mixin of ConsumesEnergy.
        - self must have the attribute P_tot_given and must not be None.
        - general depth of fairway is saved in env.graph.edges[origin, destination]["GeneralDepth"].
        - width of fairway is saved in env.graph.edges[origin, destination]["Width"]. If not given, we use 150 m.

    """

    def __init__(self, v: float, geometry = None, arrival_time = pd.Timestamp('NaT'), *args, **kwargs):
        """Initialization"""
        super().__init__(geometry = geometry, *args, **kwargs)

        if ConsumesEnergy not in type(self).__mro__:
            v = float(v)
            if (
                not isinstance(v, (int, float))
                or isinstance(v, bool)
                or not math.isfinite(v)
                or v <= 0
            ):
                raise ValueError("v must be a finite, positive speed in m/s.")
        
        self.v = v
        if pd.isna(arrival_time): 
            arrival_time = datetime.datetime.fromtimestamp(self.env.now)
        self.arrival_time = arrival_time
        self.distance = 0
        self.on_pass_node_functions = []
        self.on_pass_edge_functions = []
        self.on_complete_pass_edge_functions = []
        self.on_look_ahead_to_node_functions = []
        self.on_look_ahead_to_edge_functions = []
        self.wgs84 = pyproj.Geod(ellps="WGS84")

        # resource memory for passing nodes and edges
        self.req = None
        self.resource = None

        # keep track of distance travelled on edge
        self.distance_left_on_edge = np.nan

        self._check_attributes()
        if self.route == []:
            return

        # Set default geometry if the caller did not provide one
        if geometry is None:
            start_node = self.origin
            self.geometry = self.env.graph.nodes[start_node]["geometry"]

        # add vessel to vessels
        if not hasattr(self.env, 'vessels'):
            self.env.vessels = pd.DataFrame(columns = ['name', 'id', 'time_of_registration', 'obj'])
        
        # a vessel is registered only once
        if self.id in self.env.vessels['id'].values:
            logger.warning(f"Vessel {self.name} (id {self.id}) was already added to env.vessels; it is not added again.")
        else:
            index = len(self.env.vessels)
            time_of_registration = pd.Timestamp(datetime.datetime.fromtimestamp(self.env.now))
            if hasattr(self, 'arrival_time'):
                time_of_registration = self.arrival_time
            self.env.vessels.loc[index, :] = [self.name, self.id, time_of_registration, self]

    def _check_attributes(self):
        """Check if all required attributes are set."""
        # each node on route should have a geometry
        geoms = nx.get_node_attributes(self.graph, "geometry")
        if not all(node in geoms for node in self.route):
            raise ValueError(
                "Nodes on route must have a geometry attribute. Missing geometries for nodes: {}".format(
                    [node for node in self.route if node not in geoms]
                )
            )
    
    @property
    def _logger(self):
        """Return logger. Defaults to v0."""
        try:
            return self._logger_val
        except AttributeError:
            return "v0"

    @_logger.setter
    def _logger(self, value):
        """Check and set logger."""
        if not value in ["v0", "v1"]:
            raise ValueError("logger must be 'v0' or 'v1'")

        self._logger_val = value

    def _log(self, t, message, state, geometry, distance):
        """Call the logging function."""
        if self._logger == "v1":
            if hasattr(self, "activity_id"):
                activity_id = self.activity_id
            else:
                activity_id = None
            if state == "start":
                state = LogState.START
            elif state == "stop":
                state = LogState.STOP
            else:
                state = LogState.UNKNOWN

            self.log_entry_v1(
                t=t,
                activity_id=activity_id,
                activity_state=state,
                additional_state={
                    "geometry": geometry,
                    "message": message,
                    "distance": distance,
                },
            )
        else:
            self.log_entry_v0(
                log=f"{message} {state}",
                t=t,
                value=distance,
                geometry_log=geometry,
            )

    @property
    def current_node(self) -> Union[str, None]:
        """Return the current node on the route based on self.position_on_route."""
        if 0 <= self.position_on_route < len(self.route):
            return self.route[self.position_on_route]
        else:
            return None

    @property
    def current_edge(self) -> Union[str, None]:
        """Return the current node on the route based on self.position_on_route."""
        if 0 <= self.position_on_route < len(self.edge_route):
            return self.edge_route[self.position_on_route]
        else:
            return None

    @property
    def next_node(self) -> Union[str, None]:
        """Return the next node on the route based on self.position_on_route."""
        if 0 <= self.position_on_route < len(self.route) - 1:
            return self.route[self.position_on_route + 1]
        else:
            return None

    @property
    def route_ahead(self):
        """Return the remaining route ahead of the current position."""
        if 0 <= self.position_on_route < len(self.route):
            return self.route[self.position_on_route :]
        else:
            return []

    @property
    def edge_route_ahead(self):
        """Return the remaining route ahead of the current position."""
        if 0 <= self.position_on_route < len(self.route):
            current_node = self.route[self.position_on_route]
            for index, edge in enumerate(self.edge_route):
                if edge[0] == current_node:
                    break
            return self.edge_route[index:]
        else:
            return []


    def determine_route_to_target_node(self, target_node: str):
        """Determine the route to the target node.
        Parameters
        ----------
        target_node: str
            The target node to determine the route to.
        Returns
        -------
        list
            The route to the target node.
        """
        if target_node not in self.route_ahead:
            raise ValueError("Target node must be in the remaining route ahead.")
        # get index of first occurrence of target_node in route_ahead
        try:
            idx = self.route_ahead.index(target_node)
        except ValueError:
            warnings.warn(f"No route found to waiting area")
            return []

        # get route to target node
        route = self.route_ahead[: idx + 1]

        return route


    def update_position(self, position_on_route: int):
        """Update the position on the route.

        Parameters
        ----------
        position_on_route: int
            index of position on the route

        """
        self.position_on_route = position_on_route
        self.geometry = self.graph.nodes[self.current_node]["geometry"]

    # TODO: Move was eerst een functie met 'destination' als argument, maar dat is nu niet meer het geval. Willen we dat dit weg is?
    def move(self):
        """Moves vessel over the path defined by self.route.

        Assumption is that self.path is in the right order - vessel moves from route[0] to route[-1].

        Yields
        ------
        time it takes to travel the distance to the destination.

        """

        # Check if vessel has arrival time and let vessel wait to start moving
        current_time = datetime.datetime.fromtimestamp(self.env.now)
        delay = (self.arrival_time - current_time).total_seconds()
        if delay > 0:
            yield self.env.timeout(delay)

        # Check if vessel is at correct location - if not, move to location
        yield from self._move_to_start()

        # Set edge_route based on route
        if not hasattr(self, 'edge_route'):
            self.edge_route = node_path_to_edge_path(self.graph, self.route)  
            
        # look ahead to first node
        self.position_on_route = 0
        yield from self.look_ahead_to_node(self.route[0])
        import time as timepy
        # Move over the path and log every step
        for index, _ in enumerate(zip(self.route[:-1], self.route[1:])):
            edge = self.edge_route[index]

            # update current position
            self.update_position(index)

            try:
                yield from self.pass_node(self.current_node)
            except simpy.exceptions.Interrupt as e:
                break

            # are we already at destination?
            if self.next_node == self.current_node:
                warnings.warn(
                    "Route passes node {} twice consecutively..".format(self.current_node),
                    UserWarning,
                )
                continue

            try:
                yield from self.pass_edge(edge)
            except simpy.exceptions.Interrupt as e:
                break

            try:
                yield from self.complete_pass_edge(edge)
            except simpy.exceptions.Interrupt as e:
                break

            # we arrived at destination -> update to new position
            self.update_position(index + 1)

            # break if arrived at destination
            if self.current_edge is None:
                break

            # look ahead to next node
            try:
                yield from self.look_ahead_to_node(self.current_node)
            except simpy.exceptions.Interrupt as e:
                break

            try:
                yield from self.look_ahead_to_edge(self.current_edge)
            except simpy.exceptions.Interrupt as e:
                break



        # arrived at end of route. release resource if needed
        if self.req is not None:
            self._release_resource()

        logger.debug("  distance: " + "%4.2f" % self.distance + " m")
        if self.current_speed is not None:
            logger.debug("  sailing:  " + "%4.2f" % self.current_speed + " m/s")
            logger.debug(
                "  duration: " + "%4.2f" % ((self.distance / self.current_speed) / 3600) + " hrs"
            )
        else:
            logger.debug("  current_speed:  not set")


    def _move_to_start(self):
        """Move vessel to the start of the route.

        Yields
        ------
        The time it takes to move to the start of the route.
        """
        # Check if vessel is at correct location - if not, move to location
        vessel_origin_location = self.env.graph.nodes[self.route[0]]["geometry"]
        if self.geometry != vessel_origin_location:
            self._log(
                self.env.now,
                "Sailing to start",
                "start",
                self.geometry,
                self.distance,
            )

            start_location = self.geometry
            logger.debug("Origin: {orig}")
            logger.debug("Destination: {dest}")

            self.distance += self.wgs84.inv(
                start_location.x,
                start_location.y,
                vessel_origin_location.x,
                vessel_origin_location.y,
            )[2]

            yield self.env.timeout(self.distance / self.current_speed)
            self.geometry = vessel_origin_location

            self._log(
                self.env.now,
                "Sailing to start",
                "stop",
                self.geometry,
                self.distance,
            )


    def pass_node(self, node):
        """Pass a node and call all on_pass_node_functions

        Parameters
        ----------
        node: str
            the node to pass

        Yields
        ------
        The time it takes to pass the node.
        """
        # request resource if needed
        if "Resources" in self.graph.nodes[node].keys() and self.req is None:
            arrival = self.env.now  # remember when we arrived at the node
            # request
            yield from self._request_resource(self.graph.nodes[node]["Resources"])

            # we had to wait, log it
            if arrival != self.env.now:
                self._log(
                    arrival,
                    f"Waiting to pass node {node}",
                    "start",
                    self.graph.nodes[node]["geometry"],
                    self.distance,
                )
                self._log(
                    self.env.now,
                    f"Waiting to pass node {node}",
                    "stop",
                    self.graph.nodes[node]["geometry"],
                    self.distance,
                )

        # call all on_pass_node_functions
        for on_pass_node_function in self.on_pass_node_functions:
            yield from on_pass_node_function(node)

        # release resource if needed
        if self.req is not None:
            # only release if resource is not needed in the next edge
            if self.next_edge is None:
                self._release_resource()
            if "Resources" not in self.graph.edges[self.next_edge]:
                self._release_resource()
            elif self.graph.edges[self.next_edge]["Resources"] != self.resource:
                self._release_resource()
            else:
                pass


    def _release_resource(self):
        """Release the current resource."""
        self.resource.release(self.req)
        self.req = None
        self.resource = None


    def _request_resource(self, resource):
        """Request a resource for passing nodes and edges.

        Parameters
        ----------
        resource: simpy.Resource
            the resource to request
        Yields
        ------
        simpy.Resource request
        """
        self.resource = resource
        self.req = self.resource.request()
        yield self.req

    @property
    def next_edge(self):
        """Return the next edge on the route. based on self.position_on_route.

        Returns
        -------
        tuple(str, str) or None
            (origin, destination) of the next edge on the route.
        """
        if self.position_on_route < len(self.route) - 1:
            return self.route[self.position_on_route], self.route[self.position_on_route + 1]
        else:
            return None


    def pass_edge(self, edge):
        """pass an edge and call all on_pass_edge_functions.

        Parameters
        ----------
        origin: str
            the origin node of the edge
        destination: str
            the destination node of the edge

        Yields
        ------
        The time it takes to pass the edge.
        """
        import time as timepy
        origin, destination = edge[:2]
        k = f" on edge {edge[2]}" if len(edge) > 2 else ""

        edge_info = self.graph.edges[edge]
        orig = self.env.graph.nodes[origin]["geometry"]
        dest = self.env.graph.nodes[destination]["geometry"]
        distance = get_length_of_edge(self.graph, edge)
        self.distance_left_on_edge = distance

        # calculate velocity based on depth and power, if possible.
        self.v = self._compute_velocity_on_edge(edge)

        # Check if the edge has current info
        # NB: positive current is directed from origin to destination
        current = self._get_current(edge)
        # Wait for edge resources to become available
        # TODO: Misschien moeten we Resources ook onder Info hangen?
        if "Resources" in edge_info.keys() and self.req is None:
            arrival = self.env.now  # remember when we arrived at the edge
            yield from self._request_resource(self.graph.edges[edge]["Resources"])
            # we had to wait, log it
            if arrival != self.env.now:
                self._log(
                    arrival,
                    f"Waiting to pass edge {origin} - {destination}{k}",
                    "start",
                    orig,
                    self.distance,
                )
                self._log(
                    self.env.now,
                    f"Waiting to pass edge {origin} - {destination}{k}",
                    "stop",
                    orig,
                    self.distance,
                )

        self._log(
            self.env.now,
            f"Sailing from node {self.current_node} to node {self.next_node}{k}",
            "start",
            orig,
            self.distance,
        )

        # on pass edge functions
        for on_pass_edge_function in self.on_pass_edge_functions:
            yield from on_pass_edge_function(edge)

        # default velocity based on current speed.
        timeout = self.distance_left_on_edge / (self.current_speed + current)
        time_start = datetime.datetime.fromtimestamp(self.env.now)
        while True:
            try:
                yield self.env.timeout(timeout)
                break
            except simpy.exceptions.Interrupt as e:
                time_stop = datetime.datetime.fromtimestamp(self.env.now)
                time_sailed = (time_stop - time_start).total_seconds()
                distance_sailed = time_sailed * (self.current_speed + current)
                self.distance_left_on_edge -= distance_sailed
                timeout = self.distance_left_on_edge / (self.current_speed + current)
                time_start = time_stop
            
            # self.log_entry_v0(
            #     "Sailing from node {} to node {}{}stop".format(self.current_node, self.next_node, k),
            #     self.env.now,
            #     distance_sailed,
            #     dest,
            # )
            # raise simpy.exceptions.Interrupt(cause)
        self.distance += self.distance_left_on_edge

        self._log(
            self.env.now,
            f"Sailing from node {self.current_node} to node {self.next_node}{k}",
            "stop",
            dest,
            self.distance,  # TODO distance klopt nu niet na een sluismodule
        )
        self.geometry = dest

        # release resource if needed
        if "Resources" in edge_info.keys():
            # only release if resource is not needed in the next node
            if "Resources" not in self.graph.nodes[destination].keys():
                self._release_resource()
            elif self.resource != self.graph.nodes[destination]["Resources"]:
                self._release_resource()
                self.resource = None
            else:
                pass

    def complete_pass_edge(self, edge):
        for gen in self.on_complete_pass_edge_functions:
            yield from gen(edge)

    def look_ahead_to_node(self, node):
        for gen in self.on_look_ahead_to_node_functions:
            yield from gen(node)

    def look_ahead_to_edge(self, edge):
            for gen in self.on_look_ahead_to_edge_functions:
                yield from gen(edge)
    
    def _get_current(self, edge):
        """Get the current on the edge

        Parameters
        ----------
        origin: str
            the origin node of the edge
        destination: str
            the destination node of the edge

        Returns
        -------
        float
            the current on the edge (in m/s)
        """
        if "Current" not in self.graph.edges[edge].keys():
            # no info on current, return 0
            return 0.0
        current = self.graph.edges[edge]["Current"]
        if current != 0.0 and self.graph.is_directed() is False:
            raise TypeError(
                "Current is only available on a DiGraph. Use a Digraph to use current in your calculations."
            )

        if (self.current_speed + current) <= 0:
            raise ValueError(
                f"Current {current} m/s is larger than current speed {self.current_speed} m/s. "
                "This will result in a negative speed, which is not allowed.",
                UserWarning,
            )
        return current

    @property
    def current_speed(self):
        """return the current speed of the vessel"""
        return self.v


    def _compute_velocity_on_edge(self, edge):
        """compute the velocity on an edge, based on the energy module and the depth.

        parameters
        ----------
        origin: str
            the origin node of the edge
        destination: str
            the destination node of the edge
        """

        origin, destination = edge[:2]
        if hasattr(self,'overruled_speed') and edge in self.overruled_speed.index:
            overruled_speed = self.overruled_speed.loc[edge]
            return overruled_speed

        # check if we have the energy mixin and ptot_given
        if not isinstance(self, ConsumesEnergy):
            return self.v
        elif self.P_tot_given is None:
            return self.v

        # determine the depth of the edge
        edge_info = self.graph.edges[edge]
        try:
            depth = edge_info["GeneralDepth"]
        except KeyError:
            raise ValueError(
                f"Edge {origin} - {destination} has no GeneralDepth. " f"\n Add info or remove ConsumesEnergy mixin"
            )

        # You can input more power than is realistic
        # There are two mechanisms that reduce the power given:
        # 1. The grounding speed:
        # TODO: Als we dit laten staan, moeten we get_upperbound_for_power2v ook checken en testen.
        # TODO get_upperbound_for_power2v heeft een width standaard 150. Is dat handig?
        edge_width = self._get_general_width(edge)
        edge_width = edge_width if edge_width is not None else 150  # default width if not set

        upperbound = opentnsim.energy.strategy.get_upperbound_for_power2v_optim(self, width=edge_width, depth=depth, margin=0)
        # Here the upperbound is used to estimate the actual velocity
        power_used = min(self.P_tot_given, upperbound)
        return self.power2v(self, edge, power_used)


    def _get_general_width(self, edge):
        """Get the general width of the edge.

        Parameters
        ----------
        origin: str
            the origin node of the edge
        destination: str
            the destination node of the edge

        Returns
        -------
        float
            the general width of the edge (in m)
        """
        if "GeneralWidth" not in self.graph.edges[edge].keys():
            return None
        else:
            return self.graph.edges[edge]["GeneralWidth"]


class ContainerDependentMovable(Movable, HasContainer):
    """Mixin class: ContainerDependentMovable class
    Used for objects that move with a speed dependent on the container level

    Parameters
    ----------
    compute_v: function
        a function, given the fraction the container is filled (in [0,1]), returns the current speed
    v: float
        passed to Movable, speed of the object (in m/s)
    geometry: shapely.geometry.Point
        passed to Movable. point used to track its current location
    node: str, optional
        passed to Movable,
    route: list, optional
        passed to Movable,
    Capacity: float
        passed to HasContainer, the capacity of the container, which may either be continuous (like water) or discrete (like apples)
    level: int, default=0
        passed to HasContainer, level of the container at the beginning of the simulation
    total_requested: int, default=0
        passed to HasContainer, total amount that has been requested at the beginning of the simulation

    Attributes
    ----------
    compute_v: function
        a function, given the fraction the container is filled (in [0,1]), returns the current speed
    current_speed: float
        the current speed of the vessel (in m/s), based on the filling degree of the container
    """

    def __init__(self, compute_v, *args, **kwargs):
        super().__init__(*args, **kwargs)
        """Initialization"""
        self.compute_v = compute_v
        self.wgs84 = pyproj.Geod(ellps="WGS84")

    @property
    def current_speed(self):
        """return the current speed of the vessel, based on the filling degree of the container"""
        return self.compute_v(self.filling_degree)
