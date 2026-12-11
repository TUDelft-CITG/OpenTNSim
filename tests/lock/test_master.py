"""Unit tests for the lock master mixin (master.py).

Assumes the module lives at ``opentnsim.lock.mixins.master`` -- adjust MODULE below if it does not.

``IsLockMaster`` has no parent class of its own and relies on attributes supplied by ``IsLockComplex``
(``env``, ``waiting_areas``, ``lock_chambers``), so the tests instantiate it directly and attach those
attributes. The calculation/planning helpers from ``opentnsim.lock.utils`` and ``.calculations`` are mocked:
these tests verify the master's orchestration, not the helpers' maths.
"""
import datetime
import functools
from types import SimpleNamespace
from unittest import mock

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import simpy

MODULE = "opentnsim.lock.mixins.master"

mod = pytest.importorskip(MODULE)
IsLockMaster = mod.IsLockMaster


def patch(name, **kwargs):
    """Patch a name inside the master module."""
    return mock.patch(f"{MODULE}.{name}", **kwargs)


def drain(generator):
    """Exhaust a generator that does not need a simulation environment; return its yielded values."""
    return list(generator)


def run(env, generator):
    process = env.process(generator)
    env.run()
    return process


def recording_generator(calls, name):
    """A generator function that records its call, to stand in for a master method."""

    def fake(*args, **kwargs):
        calls.append((name, args, kwargs))
        yield from []

    return fake


@pytest.fixture
def lock_complex():
    return SimpleNamespace(registration_nodes=["R1", "R2"], lock_chambers={})


@pytest.fixture
def master(lock_complex):
    master = IsLockMaster(lock_complex=lock_complex)
    master.env = SimpleNamespace(now=0, process=mock.MagicMock())
    return master


# ---------------------------------------------------------------------------
# __init__
# ---------------------------------------------------------------------------
class TestInit:
    def test_stores_lock_complex(self, master, lock_complex):
        assert master.lock_complex is lock_complex

    def test_plannings_start_empty(self, master):
        assert master.vessel_planning.empty
        assert master.operation_planning.empty

    @pytest.mark.parametrize(
        "column",
        ["id", "direction", "waiting_area", "lock_chamber", "operation_index", "delay", "time_lock_entry_start"],
    )
    def test_vessel_planning_columns(self, master, column):
        assert column in master.vessel_planning.columns

    @pytest.mark.parametrize(
        "column",
        ["vessels", "capacity_L", "capacity_B", "time_levelling_start", "wlev_A", "wlev_B", "status", "total_delay"],
    )
    def test_operation_planning_columns(self, master, column):
        assert column in master.operation_planning.columns

    @pytest.mark.parametrize(
        "idx_attr, cols_attr, planning_attr",
        [
            ("operation_entry_idx", "operation_entry_cols", "operation_planning"),
            ("operation_lock_idx", "operation_lock_cols", "operation_planning"),
            ("operation_exit_idx", "operation_exit_cols", "operation_planning"),
            ("vessel_entry_idx", "vessel_entry_cols", "vessel_planning"),
            ("vessel_exit_idx", "vessel_exit_cols", "vessel_planning"),
        ],
    )
    def test_column_positions_match_column_names(self, master, idx_attr, cols_attr, planning_attr):
        positions = getattr(master, idx_attr)
        names = getattr(master, cols_attr)
        planning = getattr(master, planning_attr)
        assert (positions >= 0).all(), "a configured column is missing from the planning"
        assert list(planning.columns[positions]) == list(names)

    def test_extra_kwargs_are_rejected_by_object_init(self, lock_complex):
        # IsLockMaster is the last class in the cooperative chain, so unknown kwargs cannot be absorbed
        with pytest.raises(TypeError):
            IsLockMaster(lock_complex=lock_complex, unknown=1)


# ---------------------------------------------------------------------------
# register_vessel
# ---------------------------------------------------------------------------
class TestRegisterVessel:
    @staticmethod
    def prepare(master, has_registered, rows):
        master.vessel_planning = pd.DataFrame(rows, columns=["id", "waiting_area", "lock_chamber", "operation_index"])
        master.waiting_areas = {"wa1": "waiting_area_obj", "wa2": "other_waiting_area_obj"}
        master.lock_chambers = {"lock1": "chamber_obj", "lock2": "other_chamber_obj"}
        calls = []
        master.add_vessel_to_lock_operation_planning = mock.MagicMock(return_value=4)
        master.communicate_vessel_to_proceed_to_lock = recording_generator(calls, "communicate")
        master.optimize_arrival_time_previous_vessel = recording_generator(calls, "optimize")
        return calls

    @pytest.mark.parametrize("current_node, expected_direction", [("R1", 0), ("R2", 1)])
    def test_direction_follows_registration_node(self, master, current_node, expected_direction):
        vessel = SimpleNamespace(id="v1", current_node=current_node, has_registered=False)
        self.prepare(master, False, [["v1", "wa1", "lock1", 4]])

        drain(master.register_vessel(vessel))

        master.add_vessel_to_lock_operation_planning.assert_called_once_with(vessel, expected_direction)

    def test_new_vessel_is_planned_then_proceeds_and_optimizes(self, master):
        vessel = SimpleNamespace(id="v1", current_node="R1", has_registered=False)
        calls = self.prepare(master, False, [["v1", "wa1", "lock1", 4]])

        drain(master.register_vessel(vessel))

        assert [c[0] for c in calls] == ["communicate", "optimize"]
        assert calls[0][1] == (vessel, "waiting_area_obj", "chamber_obj")
        assert calls[1][1] == (vessel, 4, "chamber_obj")

    def test_already_registered_vessel_is_not_planned_again(self, master):
        vessel = SimpleNamespace(id="v1", current_node="R1", has_registered=True)
        # the vessel was registered before; its most recent planning row is the one that counts
        rows = [["v1", "wa1", "lock1", 2], ["other", "wa2", "lock2", 9], ["v1", "wa2", "lock2", 7]]
        calls = self.prepare(master, True, rows)

        drain(master.register_vessel(vessel))

        master.add_vessel_to_lock_operation_planning.assert_not_called()
        assert calls[0][1] == (vessel, "other_waiting_area_obj", "other_chamber_obj")
        assert calls[1][1] == (vessel, 7, "other_chamber_obj")


# ---------------------------------------------------------------------------
# add_vessel_to_vessel_planning
# ---------------------------------------------------------------------------
class TestAddVesselToVesselPlanning:
    @staticmethod
    def vessel(name="v1"):
        return SimpleNamespace(id=name, L=100.0, B=11.0, T=3.5, registered_to_lock=False)

    def test_adds_row_with_vessel_properties(self, master):
        vessel = self.vessel()
        index = master.add_vessel_to_vessel_planning(vessel, direction=1)

        assert index == 0
        row = master.vessel_planning.loc[0]
        assert row["id"] == "v1"
        assert row["direction"] == 1
        assert (row["L"], row["B"], row["T"]) == (100.0, 11.0, 3.5)
        assert row["waiting_area"] is None
        assert row["lock_chamber"] is None
        assert np.isnan(row["operation_index"])
        assert pd.isna(row["time_of_registration"])
        assert pd.isna(row["delay"])

    def test_marks_vessel_as_registered_to_lock(self, master):
        vessel = self.vessel()
        master.add_vessel_to_vessel_planning(vessel, direction=0)
        assert vessel.registered_to_lock is True

    def test_indices_increase_per_vessel(self, master):
        first = master.add_vessel_to_vessel_planning(self.vessel("a"), 0)
        second = master.add_vessel_to_vessel_planning(self.vessel("b"), 1)
        assert (first, second) == (0, 1)
        assert list(master.vessel_planning["id"]) == ["a", "b"]

    def test_every_planning_column_is_filled(self, master):
        master.add_vessel_to_vessel_planning(self.vessel(), 0)
        assert list(master.vessel_planning.columns) == list(master.vessel_planning.columns)
        assert len(master.vessel_planning.loc[0]) == len(master.vessel_planning.columns)


# ---------------------------------------------------------------------------
# add_vessel_to_lock_operation_planning
# ---------------------------------------------------------------------------
class TestAddVesselToLockOperationPlanning:
    OPERATION_INDEX = 3

    @pytest.fixture
    def chamber(self):
        chamber = mock.MagicMock()
        chamber.name = "lock"
        chamber.edge = ("A", "B")
        chamber.closing_gate_in_between_operations = False
        return chamber

    @pytest.fixture
    def vessel(self):
        return SimpleNamespace(
            id="v1",
            L=100.0,
            B=11.0,
            T=3.5,
            registered_to_lock=False,
            has_registered=False,
            current_node="A",
            route=["A", "B"],
            edge_route=[("A", "B")],
            env=SimpleNamespace(graph=nx.MultiGraph()),
        )

    @pytest.fixture
    def helpers(self):
        """Patch all collaborating helpers; yields the mocks by name."""
        names = [
            "_find_available_lock_operation",
            "_find_available_waiting_area",
            "calculate_vessel_approach_information",
            "_update_lock_vessel_planning",
            "calculate_lock_operation_information_and_update_planning",
            "_update_future_lock_operations_by_lock_delay_previous_operation",
            "_check_if_empty_lock_operation_is_required",
            "calculate_empty_lock_operation_information_and_update_planning",
            "_get_lock_operation_to_and_from_node",
            "_get_operation_info",
        ]
        patchers = {name: patch(name) for name in names}
        mocks = {name: p.start() for name, p in patchers.items()}
        mocks["_find_available_lock_operation"].return_value = ("lock", self.OPERATION_INDEX, False)
        mocks["_find_available_waiting_area"].return_value = "wa"
        mocks["calculate_vessel_approach_information"].return_value = {"approach": 1}
        mocks["calculate_lock_operation_information_and_update_planning"].return_value = {"op": 1}
        mocks["_check_if_empty_lock_operation_is_required"].return_value = (None, False, False, False)
        mocks["_get_lock_operation_to_and_from_node"].return_value = ("node_of_approach", "other_node")
        yield mocks
        for p in patchers.values():
            p.stop()

    @pytest.fixture
    def ready_master(self, master, chamber):
        master.lock_complex.lock_chambers = {"lock": chamber}
        return master

    # -- happy path ---------------------------------------------------------
    @pytest.mark.parametrize("edge_route", [[("A", "B")], [("B", "A")], [("X", "A"), ("A", "B"), ("B", "Z")]])
    def test_route_through_lock_returns_operation_index(self, ready_master, vessel, helpers, edge_route):
        vessel.edge_route = edge_route
        result = ready_master.add_vessel_to_lock_operation_planning(vessel, 0)
        assert result == self.OPERATION_INDEX

    def test_planning_rows_and_helper_calls(self, ready_master, chamber, vessel, helpers):
        ready_master.add_vessel_to_lock_operation_planning(vessel, 1)

        row = ready_master.vessel_planning.iloc[-1]
        assert row["waiting_area"] == "wa"
        assert row["lock_chamber"] == "lock"
        assert vessel.registered_to_lock is True

        helpers["_find_available_lock_operation"].assert_called_once_with(ready_master, vessel, 1)
        helpers["_find_available_waiting_area"].assert_called_once_with(vessel, chamber, 1)
        helpers["calculate_vessel_approach_information"].assert_called_once_with(ready_master, vessel, 1)
        helpers["_update_lock_vessel_planning"].assert_called_once_with(ready_master, 0, {"approach": 1})
        helpers["calculate_lock_operation_information_and_update_planning"].assert_called_once_with(
            chamber, vessel, self.OPERATION_INDEX, 1
        )
        helpers["_update_future_lock_operations_by_lock_delay_previous_operation"].assert_called_once_with(
            chamber, self.OPERATION_INDEX, {"op": 1}
        )

    def test_existing_operation_does_not_trigger_empty_lock_checks(self, ready_master, vessel, helpers):
        ready_master.add_vessel_to_lock_operation_planning(vessel, 0)
        helpers["_check_if_empty_lock_operation_is_required"].assert_not_called()
        helpers["calculate_empty_lock_operation_information_and_update_planning"].assert_not_called()

    # -- new operation: empty lock operations --------------------------------
    def test_new_operation_without_empty_operation_request(self, ready_master, chamber, vessel, helpers):
        helpers["_find_available_lock_operation"].return_value = ("lock", self.OPERATION_INDEX, True)
        helpers["_check_if_empty_lock_operation_is_required"].return_value = (None, False, False, False)

        ready_master.add_vessel_to_lock_operation_planning(vessel, 0)

        helpers["_check_if_empty_lock_operation_is_required"].assert_called_once_with(chamber, self.OPERATION_INDEX, 0)
        helpers["calculate_empty_lock_operation_information_and_update_planning"].assert_not_called()
        ready_master.env.process.assert_not_called()

    def test_new_operation_plans_empty_operation_in_opposite_direction(self, ready_master, chamber, vessel, helpers):
        helpers["_find_available_lock_operation"].return_value = ("lock", self.OPERATION_INDEX, True)
        helpers["_check_if_empty_lock_operation_is_required"].return_value = (None, True, False, False)

        ready_master.add_vessel_to_lock_operation_planning(vessel, 0)

        helpers["calculate_empty_lock_operation_information_and_update_planning"].assert_called_once_with(
            chamber, self.OPERATION_INDEX - 1, 1
        )
        chamber.lock_complex.operation_planning.sort_values.assert_called_once_with("time_lock_operation_start", inplace=True)
        # the operation does not have to be executed yet, so the chamber is not converted
        chamber.convert_chamber.assert_not_called()
        ready_master.env.process.assert_not_called()

    def test_empty_operation_to_be_executed_starts_chamber_conversion(self, ready_master, chamber, vessel, helpers):
        helpers["_find_available_lock_operation"].return_value = ("lock", self.OPERATION_INDEX, True)
        helpers["_check_if_empty_lock_operation_is_required"].return_value = (None, True, True, False)

        ready_master.add_vessel_to_lock_operation_planning(vessel, 0)

        helpers["_get_lock_operation_to_and_from_node"].assert_called_once_with(chamber, 0)
        chamber.convert_chamber.assert_called_once_with(new_level="node_of_approach", direction=1, close_gate=True)
        ready_master.env.process.assert_called_once_with(chamber.convert_chamber.return_value)

    @pytest.mark.parametrize(
        "first_operation, last_stop_offset_s, expected_close_gate",
        [
            (True, -1000, False),  # first operation: nothing to close the gate behind
            (False, -1000, False),  # the previous operation has finished already
            (False, +1000, True),  # the previous operation is still running
        ],
    )
    def test_close_gate_flag_when_closing_gate_in_between_operations(
        self, ready_master, chamber, vessel, helpers, first_operation, last_stop_offset_s, expected_close_gate
    ):
        chamber.closing_gate_in_between_operations = True
        chamber.prepare_lock_operation.return_value = 0.0

        now = 1_700_000_000
        ready_master.env.now = now
        current_time = datetime.datetime.fromtimestamp(now)
        ready_master.operation_planning = pd.DataFrame(
            {
                "operation_index": [self.OPERATION_INDEX - 2],
                "time_lock_operation_start": [pd.Timestamp(current_time)],
                "time_lock_operation_stop": [pd.Timestamp(current_time) + pd.Timedelta(seconds=last_stop_offset_s)],
            }
        )
        helpers["_find_available_lock_operation"].return_value = ("lock", self.OPERATION_INDEX, True)
        helpers["_check_if_empty_lock_operation_is_required"].return_value = (None, True, True, first_operation)

        ready_master.add_vessel_to_lock_operation_planning(vessel, 0)

        chamber.convert_chamber.assert_called_once_with(
            new_level="node_of_approach", direction=1, close_gate=expected_close_gate
        )

    # -- closing gate in between operations ------------------------------------
    def test_prepare_lock_operation_without_delay_changes_nothing_else(self, ready_master, chamber, vessel, helpers):
        chamber.closing_gate_in_between_operations = True
        chamber.prepare_lock_operation.return_value = 0.0

        ready_master.add_vessel_to_lock_operation_planning(vessel, 0)

        chamber.prepare_lock_operation.assert_called_once_with(self.OPERATION_INDEX, 0, vessel)
        assert helpers["_update_future_lock_operations_by_lock_delay_previous_operation"].call_count == 1

    def test_negative_prepare_delay_shifts_previous_operation(self, ready_master, chamber, vessel, helpers):
        chamber.closing_gate_in_between_operations = True
        chamber.prepare_lock_operation.return_value = -30.0
        start = pd.Timestamp("2024-01-01 12:00")
        helpers["_get_operation_info"].return_value = {"time_lock_operation_start": start}

        ready_master.add_vessel_to_lock_operation_planning(vessel, 0)

        helpers["_get_operation_info"].assert_called_once_with(chamber, self.OPERATION_INDEX)
        update = helpers["_update_future_lock_operations_by_lock_delay_previous_operation"]
        assert update.call_count == 2
        args = update.call_args_list[-1].args
        assert args[0] is chamber
        assert args[1] == self.OPERATION_INDEX - 1
        expected_time = start + pd.Timedelta(seconds=30)
        assert args[2] == {
            "time_potential_lock_gate_closure_start": expected_time,
            "time_lock_operation_stop": expected_time,
        }

    # -- route does not pass the lock -------------------------------------------
    @pytest.fixture
    def rerouting(self):
        with mock.patch("networkx.dijkstra_path") as dijkstra, patch("node_path_to_edge_path") as to_edges, patch(
            "expand_path_edges", return_value=[]
        ) as expand:
            dijkstra.side_effect = [["C", "A"], ["A", "M", "Z"]]
            to_edges.return_value = [("C", "A"), ("A", "M"), ("M", "Z")]
            yield SimpleNamespace(dijkstra=dijkstra, to_edges=to_edges, expand=expand)

    @pytest.fixture
    def vessel_off_route(self, vessel):
        vessel.current_node = "C"
        vessel.route = ["C", "X", "Z"]
        vessel.edge_route = [("C", "X"), ("X", "Z")]
        return vessel

    def test_route_is_replaced_by_route_via_lock_and_vessel_is_interrupted(
        self, ready_master, chamber, vessel_off_route, helpers, rerouting
    ):
        vessel = vessel_off_route
        with pytest.raises(simpy.Interrupt):
            ready_master.add_vessel_to_lock_operation_planning(vessel, 0)

        # current node -> lock start node -> final destination, without repeating the shared node
        assert [c.args[1:] for c in rerouting.dijkstra.call_args_list] == [("C", "A"), ("A", "Z")]
        assert vessel.route == ["C", "A", "M", "Z"]
        assert vessel.position_on_route == 0
        assert vessel.edge_route == [("C", "A"), ("A", "M"), ("M", "Z")]
        assert vessel.has_registered is True

    def test_waiting_area_is_determined_again_after_rerouting(
        self, ready_master, chamber, vessel_off_route, helpers, rerouting
    ):
        with pytest.raises(simpy.Interrupt):
            ready_master.add_vessel_to_lock_operation_planning(vessel_off_route, 0)
        assert helpers["_find_available_waiting_area"].call_count == 2
        # planning is complete before the interruption
        helpers["_update_lock_vessel_planning"].assert_called_once()
        assert ready_master.vessel_planning.iloc[-1]["waiting_area"] == "wa"

    def test_expanded_lock_edge_replaces_edge_in_route(self, ready_master, chamber, vessel_off_route, helpers, rerouting):
        vessel = vessel_off_route
        graph = nx.MultiGraph()
        graph.add_edge("A", "M", key=0, **{"Lock chamber": [chamber]})
        graph.add_edge("C", "A", key=0)
        vessel.env.graph = graph
        rerouting.expand.return_value = [[("C", "A", 0), ("A", "M", 0)]]

        with pytest.raises(simpy.Interrupt):
            ready_master.add_vessel_to_lock_operation_planning(vessel, 0)

        # only the edge that carries a lock chamber is swapped for its keyed (multigraph) version
        assert vessel.edge_route == [("C", "A"), ("A", "M", 0), ("M", "Z")]


# ---------------------------------------------------------------------------
# communicate_vessel_to_proceed_to_lock
# ---------------------------------------------------------------------------
class TestCommunicateVesselToProceedToLock:
    @staticmethod
    def make_vessel():
        def sail_to_waiting_area(*args, **kwargs):
            yield from []

        return SimpleNamespace(on_pass_edge_functions=[], sail_to_waiting_area=sail_to_waiting_area)

    def test_requests_waiting_area_and_registers_sailing_callback(self, master):
        env = simpy.Environment()
        waiting_area = SimpleNamespace(resource=simpy.Resource(env, capacity=1))
        vessel = self.make_vessel()

        run(env, master.communicate_vessel_to_proceed_to_lock(vessel, waiting_area, "chamber"))

        assert vessel.waiting_area_request.triggered
        assert len(vessel.on_pass_edge_functions) == 1
        callback = vessel.on_pass_edge_functions[0]
        assert isinstance(callback, functools.partial)
        assert callback.func == vessel.sail_to_waiting_area
        assert callback.keywords == {"waiting_area": waiting_area, "lock_chamber": "chamber"}

    def test_waits_until_waiting_area_has_capacity(self, master):
        env = simpy.Environment()
        resource = simpy.Resource(env, capacity=1)
        waiting_area = SimpleNamespace(resource=resource)
        vessel = self.make_vessel()
        registered_at = []

        def occupant():
            with resource.request() as request:
                yield request
                yield env.timeout(5)

        def proceed():
            yield from master.communicate_vessel_to_proceed_to_lock(vessel, waiting_area, "chamber")
            registered_at.append(env.now)

        env.process(occupant())
        env.process(proceed())
        env.run()

        assert registered_at == [5]


# ---------------------------------------------------------------------------
# optimize_arrival_time_previous_vessel
# ---------------------------------------------------------------------------
class TestOptimizeArrivalTimePreviousVessel:
    @pytest.fixture
    def helpers(self):
        with patch("_get_previous_assigned_vessel") as previous, patch(
            "calculate_delay_previous_vessel_to_optimize_sailing_in_process", return_value=42.0
        ) as delay, patch("_update_operation_planning_for_delayed_arrival") as update_operation, patch(
            "_update_vessel_planning_for_delayed_arrival"
        ) as update_vessel:
            yield SimpleNamespace(
                previous=previous, delay=delay, update_operation=update_operation, update_vessel=update_vessel
            )

    @staticmethod
    def chamber(minimize=True):
        return SimpleNamespace(minimize_gate_open_times=minimize, end_node="END")

    def test_nothing_happens_when_minimizing_is_disabled(self, master, helpers):
        helpers.previous.return_value = "previous_vessel"
        drain(master.optimize_arrival_time_previous_vessel("vessel", 3, self.chamber(minimize=False)))
        helpers.delay.assert_not_called()
        helpers.update_operation.assert_not_called()
        helpers.update_vessel.assert_not_called()

    def test_nothing_happens_without_previous_vessel(self, master, helpers):
        helpers.previous.return_value = None
        drain(master.optimize_arrival_time_previous_vessel("vessel", 3, self.chamber()))
        helpers.delay.assert_not_called()
        helpers.update_operation.assert_not_called()

    def test_delays_previous_vessel_and_overrules_its_speed(self, master, helpers):
        helpers.previous.return_value = "previous_vessel"
        chamber = self.chamber()
        calls = []
        master.overrule_vessel_speed = recording_generator(calls, "overrule")

        drain(master.optimize_arrival_time_previous_vessel("vessel", 3, chamber))

        helpers.previous.assert_called_once_with(master, 3)
        helpers.delay.assert_called_once_with(chamber, "vessel", "previous_vessel")
        helpers.update_operation.assert_called_once_with(master, "previous_vessel", 3, 42.0)
        helpers.update_vessel.assert_called_once_with(master, "previous_vessel", 42.0)
        assert calls == [("overrule", ("previous_vessel", "END", 42.0), {})]


# ---------------------------------------------------------------------------
# overrule_vessel_speed
# ---------------------------------------------------------------------------
class TestOverruleVesselSpeed:
    @staticmethod
    def make_vessel():
        overruled = pd.DataFrame(
            data=[], columns=["speed"], index=pd.MultiIndex.from_arrays([[], []], names=("node_start", "node_stop"))
        )
        return SimpleNamespace(
            overruled_speed=overruled, process=mock.MagicMock(), gate_open_request=mock.MagicMock()
        )

    def test_no_new_speed_information_means_no_interrupt(self, master):
        vessel = self.make_vessel()
        with patch("calculate_optimal_approach_speed_information", return_value=pd.DataFrame()):
            drain(master.overrule_vessel_speed(vessel, "END", 30.0))

        assert vessel.overruled_speed.empty
        vessel.process.interrupt.assert_not_called()
        vessel.gate_open_request.interrupt.assert_not_called()

    @pytest.mark.parametrize("delay, expected_cause", [(0.0, "0.0"), (12.5, "12.5")])
    def test_stores_speeds_and_interrupts_vessel(self, master, delay, expected_cause):
        vessel = self.make_vessel()
        speeds = pd.DataFrame({"speed": [2.0, 3.0]}, index=pd.MultiIndex.from_tuples([("A", "B"), ("B", "C")]))

        with patch("calculate_optimal_approach_speed_information", return_value=speeds) as calc:
            drain(master.overrule_vessel_speed(vessel, "END", 30.0, delay))

        calc.assert_called_once_with(master, vessel, "END", 30.0)
        assert vessel.overruled_speed.loc[("A", "B"), "speed"] == 2.0
        assert vessel.overruled_speed.loc[("B", "C"), "speed"] == 3.0
        assert len(vessel.overruled_speed) == 2
        vessel.process.interrupt.assert_called_once_with()
        vessel.gate_open_request.interrupt.assert_called_once_with(expected_cause)
