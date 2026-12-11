"""Unit tests for the lock complex mixins (complex.py).

Assumes the module lives at ``opentnsim.lock.mixins.complex`` -- adjust MODULE below if it does not.

Approach:
* ``IsLockWaitingArea`` -- the input validation happens before the cooperative ``super().__init__``,
  so it can be tested with plain arguments and mocks.
* ``LockComplexTraversable`` -- methods are called as plain functions on a stub ``self``
  (a ``SimpleNamespace`` with a real ``simpy.Environment``), so no full vessel is needed.
* ``IsLockComplex`` -- the cooperative ``__init__`` chain is cut off by replacing ``SimpyObject.__init__``.
"""
import datetime
import functools
from types import SimpleNamespace
from unittest import mock

import networkx as nx
import pandas as pd
import pytest
import simpy

MODULE = "opentnsim.lock.mixins.complex"

mod = pytest.importorskip(MODULE)
LockComplexTraversable = mod.LockComplexTraversable
IsLockWaitingArea = mod.IsLockWaitingArea
IsLockComplex = mod.IsLockComplex


def patch(name, **kwargs):
    """Patch a name inside the complex module."""
    return mock.patch(f"{MODULE}.{name}", **kwargs)


def run(env, generator):
    """Run a generator as a simpy process until the simulation is done."""
    process = env.process(generator)
    env.run()
    return process


def make_env(graph=None):
    env = simpy.Environment()
    env.graph = graph if graph is not None else nx.Graph()
    return env


# ---------------------------------------------------------------------------
# IsLockWaitingArea: input validation
# ---------------------------------------------------------------------------
class TestWaitingAreaValidation:
    def test_no_location_input_at_all(self):
        with pytest.raises(ValueError, match="does not have any input"):
            IsLockWaitingArea()

    def test_edge_without_distance_from_edge_start(self):
        with pytest.raises(ValueError, match="edge, but not an distance_from_edge_start"):
            IsLockWaitingArea(edge=("A", "B"))

    def test_distance_from_edge_start_without_edge(self):
        with pytest.raises(ValueError, match="distance_from_edge_start, but not an edge"):
            IsLockWaitingArea(distance_from_edge_start=10.0)

    def test_lock_chamber_without_gate_distance(self):
        with pytest.raises(ValueError, match="attached to a lock_chamber, but does not have a distance"):
            IsLockWaitingArea(lock_chamber=mock.MagicMock())

    @pytest.mark.parametrize("kwarg", ["distance_from_lock_gate_A", "distance_from_lock_gate_B"])
    def test_gate_distance_without_lock_chamber(self, kwarg):
        with pytest.raises(ValueError, match="not attached to a lock chamber"):
            IsLockWaitingArea(**{kwarg: 10.0})

    @pytest.mark.parametrize("kwarg", ["distance_from_lock_gate_A", "distance_from_lock_gate_B"])
    def test_conflicting_distances(self, kwarg):
        with pytest.raises(ValueError, match="Multiple distances"):
            IsLockWaitingArea(
                edge=("A", "B"),
                distance_from_edge_start=5.0,
                lock_chamber=mock.MagicMock(),
                **{kwarg: 10.0},
            )


class TestWaitingAreaEdgeLookup:
    """When the waiting area is further from the gate than the lock edge is long, the edge is looked up."""

    @staticmethod
    def make_lock(aligned=True):
        lock = mock.MagicMock()
        lock.edge = ("A", "B")
        lock.aligned = aligned
        lock.distance_from_start_node_to_lock_gate_A = 10.0
        lock.distance_from_end_node_to_lock_gate_B = 20.0
        return lock

    def test_gate_A_multiple_edges_raises(self):
        lock = self.make_lock()
        with patch("get_edges_at_a_distance", return_value=[("X", "A"), ("Y", "A")]) as get_edges:
            with pytest.raises(ValueError, match="multiple edges"):
                IsLockWaitingArea(lock_chamber=lock, distance_from_lock_gate_A=50.0)
        # 50 m from gate A, of which 10 m on the lock edge itself
        get_edges.assert_called_once_with(lock.env.graph, "A", "B", 40.0)

    def test_gate_B_multiple_edges_raises(self):
        lock = self.make_lock()
        with patch("get_edges_at_a_distance", return_value=[]) as get_edges:
            with pytest.raises(ValueError, match="multiple edges"):
                IsLockWaitingArea(lock_chamber=lock, distance_from_lock_gate_B=50.0)
        get_edges.assert_called_once_with(lock.env.graph, "B", "A", 30.0)

    def test_gate_A_unaligned_lock_uses_reversed_edge(self):
        lock = self.make_lock(aligned=False)
        with patch("get_edges_at_a_distance", return_value=[]) as get_edges:
            with pytest.raises(ValueError):
                IsLockWaitingArea(lock_chamber=lock, distance_from_lock_gate_A=50.0)
        get_edges.assert_called_once_with(lock.env.graph, "B", "A", 40.0)


# ---------------------------------------------------------------------------
# LockComplexTraversable.register_to_lock_master
# ---------------------------------------------------------------------------
class FakeLockComplex:
    def __init__(self):
        self.registered = []

    def register_vessel(self, vessel):
        self.registered.append(vessel)
        yield vessel.env.timeout(1)


class TestRegisterToLockMaster:
    def test_registers_only_upcoming_complexes_on_the_node(self):
        env = make_env()
        vessel = SimpleNamespace(env=env)
        on_node_and_upcoming = FakeLockComplex()
        on_node_only = FakeLockComplex()
        upcoming_only = FakeLockComplex()

        with patch("_get_lock_object_on_registration_node", return_value=[on_node_and_upcoming, on_node_only]), patch(
            "_get_upcoming_lock_complexes", return_value={"k1": on_node_and_upcoming, "k2": upcoming_only}
        ):
            run(env, LockComplexTraversable.register_to_lock_master(vessel, "node"))

        assert on_node_and_upcoming.registered == [vessel]
        assert on_node_only.registered == []
        assert upcoming_only.registered == []
        assert env.now == 1

    def test_no_complexes_means_no_events(self):
        env = make_env()
        vessel = SimpleNamespace(env=env)
        with patch("_get_lock_object_on_registration_node", return_value=[]), patch(
            "_get_upcoming_lock_complexes", return_value={}
        ):
            run(env, LockComplexTraversable.register_to_lock_master(vessel, "node"))
        assert env.now == 0


# ---------------------------------------------------------------------------
# LockComplexTraversable.sail_to_waiting_area / request_to_pass_waiting_area
# ---------------------------------------------------------------------------
class TestSailToWaitingArea:
    EDGE = ("A", "B")

    @staticmethod
    def make_vessel(env, route_ahead=("A", "B", "C"), current_speed=1.0):
        calls = {"passed": []}

        def request_to_pass_waiting_area(lock_chamber, waiting_area):
            calls["passed"].append((lock_chamber, waiting_area))
            yield env.timeout(0)

        vessel = SimpleNamespace(
            env=env,
            route_ahead=list(route_ahead),
            distance=0.0,
            logbook=[{"Geometry": "last_geom"}],
            log_entry_v0=mock.MagicMock(),
            current_speed=current_speed,
            request_to_pass_waiting_area=request_to_pass_waiting_area,
        )
        return vessel, calls

    def test_skips_when_route_has_one_node_left(self):
        env = make_env()
        vessel, calls = self.make_vessel(env, route_ahead=("A",))
        run(env, LockComplexTraversable.sail_to_waiting_area(vessel, self.EDGE, object(), object()))
        assert calls["passed"] == []
        vessel.log_entry_v0.assert_not_called()

    def test_skips_when_edge_has_no_waiting_area(self):
        graph = nx.Graph()
        graph.add_edge("A", "B")
        env = make_env(graph)
        vessel, calls = self.make_vessel(env)
        run(env, LockComplexTraversable.sail_to_waiting_area(vessel, self.EDGE, object(), object()))
        assert calls["passed"] == []

    def test_skips_when_waiting_area_is_not_on_edge(self):
        graph = nx.Graph()
        graph.add_edge("A", "B", **{"Waiting area": [object()]})
        env = make_env(graph)
        vessel, calls = self.make_vessel(env)
        run(env, LockComplexTraversable.sail_to_waiting_area(vessel, self.EDGE, object(), object()))
        assert calls["passed"] == []

    @staticmethod
    def env_with_waiting_area():
        waiting_area = SimpleNamespace(geometry="wa_geom")
        graph = nx.Graph()
        graph.add_edge("A", "B", **{"Waiting area": [waiting_area]})
        return make_env(graph), waiting_area

    def test_sails_logs_and_requests_to_pass(self):
        env, waiting_area = self.env_with_waiting_area()
        vessel, calls = self.make_vessel(env)
        lock_chamber = object()

        with patch("calculate_sailing_time_to_waiting_area", return_value=(datetime.timedelta(seconds=10), 100.0, 10.0)):
            run(env, LockComplexTraversable.sail_to_waiting_area(vessel, self.EDGE, waiting_area, lock_chamber))

        assert env.now == 10
        assert vessel.distance == 100.0
        assert calls["passed"] == [(lock_chamber, waiting_area)]
        messages = [c.args[0] for c in vessel.log_entry_v0.call_args_list]
        assert messages == ["Sailing to waiting area start", "Sailing to waiting area stop"]

    def test_no_logging_when_already_at_waiting_area(self):
        env, waiting_area = self.env_with_waiting_area()
        vessel, calls = self.make_vessel(env)

        with patch("calculate_sailing_time_to_waiting_area", return_value=(datetime.timedelta(0), 0.0, 10.0)):
            run(env, LockComplexTraversable.sail_to_waiting_area(vessel, self.EDGE, waiting_area, "chamber"))

        assert env.now == 0
        vessel.log_entry_v0.assert_not_called()
        assert calls["passed"] == [("chamber", waiting_area)]

    def test_interrupt_recomputes_remaining_time_with_current_speed(self):
        env, waiting_area = self.env_with_waiting_area()
        # planned: 10 s at 2 m/s; after 4 s the vessel slows down to 1 m/s
        vessel, calls = self.make_vessel(env, current_speed=1.0)

        with patch("calculate_sailing_time_to_waiting_area", return_value=(datetime.timedelta(seconds=10), 20.0, 2.0)):
            process = env.process(LockComplexTraversable.sail_to_waiting_area(vessel, self.EDGE, waiting_area, "chamber"))

            def interrupter():
                yield env.timeout(4)
                process.interrupt()

            env.process(interrupter())
            env.run()

        # 6 s left at 2 m/s = 12 m, sailed at 1 m/s = 12 s -> finishes at t = 4 + 12
        assert env.now == 16
        assert vessel.distance == 20.0
        assert len(calls["passed"]) == 1


class TestRequestToPassWaitingArea:
    def test_delegates_to_lock_chamber(self):
        env = make_env()
        recorded = []

        class Chamber:
            def allow_vessel_to_pass_waiting_area(self, vessel, lock_chamber, waiting_area):
                recorded.append((vessel, lock_chamber, waiting_area))
                yield env.timeout(2)

        chamber, vessel, waiting_area = Chamber(), SimpleNamespace(), object()
        run(env, LockComplexTraversable.request_to_pass_waiting_area(vessel, chamber, waiting_area))

        assert recorded == [(vessel, chamber, waiting_area)]
        assert env.now == 2


# ---------------------------------------------------------------------------
# LockComplexTraversable.sail_to_lock_chamber
# ---------------------------------------------------------------------------
class TestSailToLockChamber:
    @staticmethod
    def make_vessel(env):
        overruled = pd.DataFrame({"speed": [1.0]}, index=pd.MultiIndex.from_tuples([("A", "B")]))
        return SimpleNamespace(
            env=env,
            distance=0.0,
            logbook=[{"Geometry": "last_geom"}],
            log_entry_v0=mock.MagicMock(),
            current_speed=1.0,
            overruled_speed=overruled,
        )

    def sail(self, waiting_area_edge, lock_edge=("C", "D"), distance_to_lock=100.0, speed=2.0):
        env = make_env()
        vessel = self.make_vessel(env)
        lock_chamber = SimpleNamespace(edge=lock_edge)
        waiting_area = SimpleNamespace(edge=waiting_area_edge, distance_from_edge_start=20.0)
        with patch("_get_distance_to_lock", return_value=distance_to_lock), patch(
            "_get_lock_gate_position", return_value="gate_geom"
        ), patch("_get_vessel_sailing_in_speed", return_value=speed):
            run(env, LockComplexTraversable.sail_to_lock_chamber(vessel, lock_chamber, waiting_area, 0))
        return env, vessel

    def test_waiting_area_on_other_edge(self):
        env, vessel = self.sail(("A", "B"))
        assert env.now == 50  # 100 m / 2 m/s
        assert vessel.distance == 100.0

    @pytest.mark.parametrize("waiting_area_edge", [("C", "D"), ("D", "C")])
    def test_waiting_area_on_lock_edge_corrects_distance(self, waiting_area_edge):
        env, vessel = self.sail(waiting_area_edge)
        assert env.now == 40  # (100 - 20) m / 2 m/s
        assert vessel.distance == 80.0

    def test_overruled_speeds_are_cleared_and_events_logged(self):
        _, vessel = self.sail(("A", "B"))
        assert vessel.overruled_speed.empty
        messages = [c.args[0] for c in vessel.log_entry_v0.call_args_list]
        assert messages == ["Sailing to first lock gate start", "Sailing to first lock gate stop"]
        assert vessel.log_entry_v0.call_args_list[-1].args[-1] == "gate_geom"


# ---------------------------------------------------------------------------
# LockComplexTraversable.sail_to_position_in_lock_chamber
# ---------------------------------------------------------------------------
class TestSailToPositionInLockChamber:
    @pytest.mark.parametrize(
        "direction, aligned, expected_edge, expected_distance",
        [
            (0, True, ("A", "B"), 5.0 + 110.0),
            (1, True, ("B", "A"), 7.0 + 110.0),
            (0, False, ("B", "A"), 5.0 + 110.0),
            (1, False, ("A", "B"), 7.0 + 110.0),
        ],
    )
    def test_position_and_timing(self, direction, aligned, expected_edge, expected_distance):
        env = make_env()
        vessel = SimpleNamespace(env=env, distance=0.0, L=20.0, log_entry_v0=mock.MagicMock(), current_speed=1.0)
        lock_chamber = SimpleNamespace(
            edge=("A", "B"),
            edge_reversed=("B", "A"),
            aligned=aligned,
            length=SimpleNamespace(level=100.0),
            distance_from_start_node_to_lock_gate_A=5.0,
            distance_from_end_node_to_lock_gate_B=7.0,
            crs_m="EPSG:4087",
        )

        with patch("_get_lock_gate_position", return_value="gate_geom"), patch(
            "_get_vessel_sailing_speed_in_lock", return_value=2.0
        ), patch("calculate_location_over_edges", return_value="position") as location:
            run(env, LockComplexTraversable.sail_to_position_in_lock_chamber(vessel, lock_chamber, direction))

        location.assert_called_once_with(env.graph, expected_edge, expected_distance, crs_m="EPSG:4087")
        assert vessel.distance_position_from_first_lock_gate == 110.0  # chamber length + half the vessel length
        assert env.now == 55  # 110 m / 2 m/s
        assert vessel.distance == 110.0
        assert vessel.position_in_lock == "position"
        messages = [c.args[0] for c in vessel.log_entry_v0.call_args_list]
        assert messages == ["Sailing to position in lock start", "Sailing to position in lock stop"]


# ---------------------------------------------------------------------------
# LockComplexTraversable.sail_out_of_lock_chamber
# ---------------------------------------------------------------------------
class TestSailOutOfLockChamber:
    @pytest.mark.parametrize("direction", [0, 1])
    def test_sails_remaining_distance_to_second_gate(self, direction):
        env = make_env()
        vessel = SimpleNamespace(
            env=env,
            distance=0.0,
            position_in_lock="position",
            distance_position_from_first_lock_gate=110.0,
            log_entry_v0=mock.MagicMock(),
        )
        lock_chamber = SimpleNamespace(lock_length=200.0)

        with patch("_get_lock_gate_position", return_value="gate_geom") as gate, patch(
            "_get_vessel_sailing_speed_out_lock", return_value=3.0
        ):
            run(env, LockComplexTraversable.sail_out_of_lock_chamber(vessel, lock_chamber, direction))

        gate.assert_called_once_with(lock_chamber, 1 - direction)  # the gate on the far side
        assert env.now == 30  # (200 - 110) m / 3 m/s
        assert vessel.distance == 90.0
        messages = [c.args[0] for c in vessel.log_entry_v0.call_args_list]
        assert messages == ["Sailing to second lock gate start", "Sailing to second lock gate stop"]
        assert vessel.log_entry_v0.call_args_list[-1].args[-1] == "gate_geom"


# ---------------------------------------------------------------------------
# LockComplexTraversable.leave_lock_complex
# ---------------------------------------------------------------------------
class TestLeaveLockComplex:
    @staticmethod
    def setup(distance_from_end_node_to_lock_gate_B):
        graph = nx.Graph()
        graph.add_node("A", geometry="geom_A")
        graph.add_node("B", geometry="geom_B")
        graph.add_edge("A", "B", length_m=500.0)
        env = make_env(graph)
        lock_chamber = mock.MagicMock()
        lock_chamber.env = env
        lock_chamber.edge = ("A", "B")
        lock_chamber.aligned = True
        lock_chamber.crs_m = "EPSG:4087"
        lock_chamber.gate_B.geometry = "gate_B_geom"
        lock_chamber.sailing_distance_to_crossing_point_B = 370.0
        lock_chamber.distance_from_end_node_to_lock_gate_B = distance_from_end_node_to_lock_gate_B
        vessel = SimpleNamespace(
            env=env,
            distance=0.0,
            current_edge=("A", "B"),
            current_node="B",
            current_speed=1.0,
            log_entry_v0=mock.MagicMock(),
            on_pass_edge_functions=[],
        )
        return env, vessel, lock_chamber

    def test_lock_edge_too_short_registers_callback_and_stops_at_edge_end(self):
        env, vessel, lock_chamber = self.setup(distance_from_end_node_to_lock_gate_B=100.0)

        with patch("_get_vessel_sailing_out_speed", return_value=5.0):
            run(env, LockComplexTraversable.leave_lock_complex(vessel, lock_chamber, 0))

        # only 100 m of the 370 m crossing distance is on this edge
        assert env.now == 20
        assert vessel.distance == 100.0
        assert vessel.distance_left_on_edge == 0
        assert vessel.leaving_lock_complex is True
        assert len(vessel.on_pass_edge_functions) == 1
        callback = vessel.on_pass_edge_functions[0]
        assert isinstance(callback, functools.partial)
        assert callback.func is lock_chamber.allow_vessel_to_sail_out_of_lock
        assert callback.keywords == {"vessel": vessel, "direction": 0}

        start, stop = vessel.log_entry_v0.call_args_list
        assert start.args[0] == "Sailing to lock complex exit start"
        assert start.args[-1] == "gate_B_geom"
        assert stop.args[0] == "Sailing to lock complex exit stop"
        assert stop.args[-1] == "geom_B"

    def test_callback_is_registered_only_once(self):
        env, vessel, lock_chamber = self.setup(distance_from_end_node_to_lock_gate_B=100.0)
        with patch("_get_vessel_sailing_out_speed", return_value=5.0):
            run(env, LockComplexTraversable.leave_lock_complex(vessel, lock_chamber, 0))
            run(env, LockComplexTraversable.leave_lock_complex(vessel, lock_chamber, 0))
        assert len(vessel.on_pass_edge_functions) == 1

    def test_crossing_point_on_lock_edge_removes_callback_and_stops_inside_edge(self):
        env, vessel, lock_chamber = self.setup(distance_from_end_node_to_lock_gate_B=400.0)
        other_function = lambda *args, **kwargs: None
        callback = functools.partial(lock_chamber.allow_vessel_to_sail_out_of_lock, vessel=vessel, direction=0)
        vessel.on_pass_edge_functions = [other_function, callback]
        vessel.leaving_lock_complex = True

        with patch("_get_vessel_sailing_out_speed", return_value=5.0), patch(
            "calculate_location_over_edges", return_value="crossing_geom"
        ) as location:
            run(env, LockComplexTraversable.leave_lock_complex(vessel, lock_chamber, 0))

        assert vessel.on_pass_edge_functions == [other_function]
        assert not hasattr(vessel, "leaving_lock_complex")
        assert vessel.distance_left_on_edge == 30.0  # 400 m available, 370 m to be sailed
        location.assert_called_once_with(env.graph, ("A", "B"), 470.0, crs_m="EPSG:4087")
        assert env.now == 74  # 370 m / 5 m/s
        assert vessel.distance == 370.0
        assert vessel.log_entry_v0.call_args_list[-1].args[-1] == "crossing_geom"


# ---------------------------------------------------------------------------
# IsLockComplex.__init__
# ---------------------------------------------------------------------------
def named(name):
    return SimpleNamespace(name=name)


@pytest.fixture
def build_complex():
    """Build an IsLockComplex with the cooperative parent __init__ chain and the geometry checks mocked out."""

    def build(graph=None, **kwargs):
        if graph is None:
            graph = nx.Graph()
            graph.add_nodes_from(["R1", "R2"])
        env = SimpleNamespace(graph=graph)
        parent_kwargs = {}

        def fake_parent_init(self, *args, **kw):
            self.env = env
            parent_kwargs.update(kw)

        with mock.patch.object(mod.SimpyObject, "__init__", fake_parent_init), patch(
            "check_lock_complex_geometry"
        ) as geometry_check, patch("check_all_paths_through_registration") as paths_check:
            complex_ = IsLockComplex(**kwargs)
        return complex_, SimpleNamespace(
            graph=graph, parent_kwargs=parent_kwargs, geometry_check=geometry_check, paths_check=paths_check
        )

    return build


class TestIsLockComplex:
    def test_registers_chambers_and_waiting_areas_by_name(self, build_complex):
        chamber, area = named("chamber"), named("area")
        complex_, _ = build_complex(lock_chambers=[chamber], waiting_areas=[area], registration_nodes=["R1"])

        assert complex_.lock_chambers == {"chamber": chamber}
        assert complex_.waiting_areas == {"area": area}
        assert chamber.lock_complex is complex_
        assert area.lock_complex is complex_

    def test_accepts_dicts_for_chambers_and_waiting_areas(self, build_complex):
        chamber, area = named("chamber"), named("area")
        complex_, _ = build_complex(
            lock_chambers={"x": chamber}, waiting_areas={"y": area}, registration_nodes=["R1"]
        )
        # keys of the input dict are ignored, the object's own name is used
        assert complex_.lock_chambers == {"chamber": chamber}
        assert complex_.waiting_areas == {"area": area}

    def test_lock_complex_is_passed_to_parent_init(self, build_complex):
        complex_, info = build_complex(lock_chambers=[], waiting_areas=[], registration_nodes=["R1"])
        assert info.parent_kwargs["lock_complex"] is complex_

    def test_registration_nodes_are_marked_in_graph(self, build_complex):
        complex_, info = build_complex(lock_chambers=[], waiting_areas=[], registration_nodes=["R1", "R2"])
        assert info.graph.nodes["R1"]["Lock_registration_node"] == [complex_]
        assert info.graph.nodes["R2"]["Lock_registration_node"] == [complex_]

    def test_registration_node_keeps_other_complexes_and_avoids_duplicates(self, build_complex):
        other = object()
        graph = nx.Graph()
        graph.add_node("R1", Lock_registration_node=[other])
        complex_, info = build_complex(graph=graph, lock_chambers=[], waiting_areas=[], registration_nodes=["R1", "R1"])
        assert graph.nodes["R1"]["Lock_registration_node"] == [other, complex_]

    def test_geometry_and_path_checks_are_run(self, build_complex):
        complex_, info = build_complex(lock_chambers=[], waiting_areas=[], registration_nodes=["R1"])
        info.geometry_check.assert_called_once_with(complex_)
        info.paths_check.assert_called_once_with(complex_)

    def test_unknown_registration_node_raises(self, build_complex):
        with pytest.raises(KeyError):
            build_complex(lock_chambers=[], waiting_areas=[], registration_nodes=["does_not_exist"])
