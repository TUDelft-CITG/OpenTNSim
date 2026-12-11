"""Unit tests for the lock chamber operator mixin (operator.py).

Assumes the module lives at ``opentnsim.lock.mixins.operator`` -- adjust MODULE below if it does not.

``IsLockChamberOperator`` expects its host class (``IsLockChamber``) to provide ``env``, gates, a resource, a
length container, etc. The tests build a tiny host class on top of it and attach simple stand-ins for those
attributes (real ``simpy`` resources, ``SimpleNamespace`` gates). Helpers from ``opentnsim.lock.utils`` and
``.calculations`` are mocked: these tests verify the operator's orchestration, not the helpers' maths.

Not covered: the ``has_water_level`` branches of ``close_gate`` / ``open_gate`` (they need real hydrodynamic data).
"""
import datetime
import functools
import inspect
import math
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import simpy

BASE = 1_700_000_000  # a realistic simulation start; times near the 1970 epoch fail on Windows

def T(seconds):
    """Planning timestamp `seconds` after the start of the BASE-shifted environment."""
    return ts(BASE + seconds)

MODULE = "opentnsim.lock.mixins.operator"

mod = pytest.importorskip(MODULE)
IsLockChamberOperator = mod.IsLockChamberOperator


def patch(name, **kwargs):
    """Patch a name inside the operator module."""
    return mock.patch(f"{MODULE}.{name}", **kwargs)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
class _Base:
    """Stands in for the rest of the lock chamber's MRO: it provides ``env``."""

    def __init__(self, env=None, **kwargs):
        self.env = env


class Operator(IsLockChamberOperator, _Base):
    pass


def ts(seconds):
    """The planning timestamp that corresponds to ``env.now == seconds``."""
    return pd.Timestamp(datetime.datetime.fromtimestamp(seconds))


def drain(generator):
    return list(generator)


def run(env, generator):
    process = env.process(generator)
    env.run()
    return process


def recorder(calls, name, env=None):
    """A generator function that records (name, now, args, kwargs), to stand in for an operator method."""

    def fake(*args, **kwargs):
        calls.append((name, env.now if env is not None else None, args, kwargs))
        yield from []

    return fake


def make_gate(env, name):
    return SimpleNamespace(name=name, resource=simpy.Resource(env, capacity=1), log_entry_v0=mock.MagicMock())


def make_vessel(env, vessel_id="v1"):
    return SimpleNamespace(
        env=env,
        id=vessel_id,
        L=100.0,
        distance=0.0,
        logbook=[{"Geometry": "geom_v"}],
        log_entry_v0=mock.MagicMock(),
        on_pass_edge_functions=[],
    )


def messages(log_mock):
    return [c.args[0] for c in log_mock.call_args_list]


@pytest.fixture
def env():
    return simpy.Environment()


@pytest.fixture
def operator(env):
    op = Operator(env=env)
    op.name = "lock"
    op.start_node, op.end_node = "A", "B"
    op.gate_open_at_node = "A"
    op.gate_A = make_gate(env, "A")
    op.gate_B = make_gate(env, "B")
    op.gate_A_open = True
    op.gate_B_open = True
    op.levelling = SimpleNamespace(resource=simpy.Resource(env, capacity=1))
    op.resource = simpy.Resource(env, capacity=10)
    op.length = simpy.Container(env, capacity=200, init=200)
    op.gate_opening_time = 300.0
    op.gate_closing_time = 300.0
    op.has_salinity = False
    op.has_water_level = False
    op.geometry = "geom_lock"
    op.log_entry_v0 = mock.MagicMock()
    op.lock_complex = SimpleNamespace(vessel_planning=pd.DataFrame(), operation_planning=pd.DataFrame())
    return op


def all_released(operator):
    return (
        operator.gate_A.resource.count == 0
        and operator.levelling.resource.count == 0
        and operator.gate_B.resource.count == 0
    )


# ---------------------------------------------------------------------------
# __init__
# ---------------------------------------------------------------------------
class TestInit:
    def test_defaults(self, env):
        op = Operator(env=env)
        assert op.min_vessels_in_operation == 0
        assert op.max_vessels_in_operation == math.inf
        assert op.clustering_time == 1800
        assert op.water_level_difference_limit_to_open_gate == 0.05
        assert op.start_sailing_out_time_after_gate_have_been_opened == 0.0
        assert op.minimize_gate_open_times is False
        assert op.closing_gate_in_between_operations is False
        assert op.closing_gate_in_between_arrivals is False
        assert op.close_gate_before_vessel_is_laying_still is False

    def test_seconds_are_converted_to_timedeltas(self, env):
        op = Operator(env=env)
        assert op.minimum_delay_to_close_gate == pd.Timedelta(seconds=120)
        assert op.minimum_advance_to_open_gate == pd.Timedelta(seconds=180)
        assert op.minimum_time_between_operations == pd.Timedelta(0)
        assert op.sailing_in_time_gap_through_gate == pd.Timedelta(seconds=180)
        assert op.sailing_out_time_gap_through_gate == pd.Timedelta(seconds=180)
        assert op.sailing_in_time_gap_after_berthing_previous_vessel == pd.Timedelta(0)
        assert op.sailing_out_time_gap_after_berthing_previous_vessel == pd.Timedelta(0)

    def test_custom_values(self, env):
        op = Operator(
            env=env,
            min_vessels_in_operation=2,
            max_vessels_in_operation=5,
            minimum_delay_to_close_gate=60.0,
            sailing_in_time_gap_through_gate=45.0,
            minimize_gate_open_times=True,
            closing_gate_in_between_operations=True,
        )
        assert op.min_vessels_in_operation == 2
        assert op.max_vessels_in_operation == 5
        assert op.minimum_delay_to_close_gate == pd.Timedelta(seconds=60)
        assert op.sailing_in_time_gap_through_gate == pd.Timedelta(seconds=45)
        assert op.minimize_gate_open_times is True
        assert op.closing_gate_in_between_operations is True

    def test_creates_filter_stores_on_the_environment(self, env):
        op = Operator(env=env)
        for store in (op.wait_for_other_vessels, op.wait_for_levelling, op.wait_for_other_vessel_to_arrive):
            assert isinstance(store, simpy.FilterStore)
        assert len({id(op.wait_for_other_vessels), id(op.wait_for_levelling), id(op.wait_for_other_vessel_to_arrive)}) == 3

    def test_store_used_when_waiting_for_other_vessels_exists(self, env):
        op = Operator(env=env)
        store = op.wait_for_other_vessel_to_arrive

        assert isinstance(store, simpy.FilterStore)
        assert store is not op.wait_for_other_vessels  # a separate store, so the filter only sees operations

        # the filter on operation_index works, and the store runs on the operator's environment
        received = []

        def getter():
            item = yield store.get(lambda operation: operation.operation_index == 2)
            received.append((env.now, item.operation_index))

        def putter():
            yield env.timeout(1)
            yield store.put(SimpleNamespace(operation_index=1))  # not matching: getter keeps waiting
            yield env.timeout(1)
            yield store.put(SimpleNamespace(operation_index=2))

        env.process(getter())
        env.process(putter())
        env.run()

        assert received == [(2, 2)]


# ---------------------------------------------------------------------------
# communicate_* methods
# ---------------------------------------------------------------------------
class TestCommunicateVesselToStartApproachingLockChamber:
    def test_releases_waiting_area_and_adds_vessel_functions(self, operator, env):
        waiting_area = SimpleNamespace(
            resource=simpy.Resource(env, capacity=1),
            edge=("W1", "W2"),
            distance_waiting_area_to_end_edge=42.0,
        )
        vessel = make_vessel(env)
        vessel.waiting_area_request = waiting_area.resource.request()
        vessel.overruled_speed = pd.DataFrame(
            data=[], columns=["speed"], index=pd.MultiIndex.from_arrays([[], []], names=("node_start", "node_stop"))
        )

        with patch("_get_vessel_sailing_in_speed", return_value=2.5) as speed:
            run(env, operator.communicate_vessel_to_start_approaching_lock_chamber(vessel, waiting_area, 0))

        assert waiting_area.resource.count == 0
        speed.assert_called_once_with(operator, vessel, 0)
        assert vessel.overruled_speed.loc[("W1", "W2"), "speed"] == 2.5
        assert vessel.distance_left_on_edge == 42.0

        functions = vessel.on_pass_edge_functions
        assert [f.func for f in functions] == [
            operator.allow_vessel_to_sail_into_lock,
            operator.allow_vessel_to_be_locked,
            operator.allow_vessel_to_sail_out_of_lock,
        ]
        assert functions[0].keywords == {"vessel": vessel, "waiting_area": waiting_area}
        assert functions[1].keywords == {"vessel": vessel}
        assert functions[2].keywords == {"vessel": vessel}


class TestDelegatingCommunicateMethods:
    @staticmethod
    def vessel_with_recorders(calls):
        return SimpleNamespace(
            sail_to_lock_chamber=recorder(calls, "sail_to_lock_chamber"),
            sail_to_position_in_lock_chamber=recorder(calls, "sail_to_position"),
            sail_out_of_lock_chamber=recorder(calls, "sail_out"),
            leave_lock_complex=recorder(calls, "leave_lock_complex"),
            on_pass_edge_functions=[],
        )

    def test_sail_to_lock_chamber(self, operator):
        calls = []
        vessel = self.vessel_with_recorders(calls)
        drain(operator.communicate_vessel_to_sail_to_lock_chamber("waiting_area", vessel, 1))
        assert calls == [("sail_to_lock_chamber", None, (operator, "waiting_area", 1), {})]

    def test_sail_to_position_in_lock_chamber(self, operator):
        calls = []
        vessel = self.vessel_with_recorders(calls)
        drain(operator.communicate_vessel_to_sail_to_position_in_lock_chamber(vessel, 1))
        assert calls == [("sail_to_position", None, (operator, 1), {})]

    def test_leave_lock_complex(self, operator):
        calls = []
        vessel = self.vessel_with_recorders(calls)
        drain(operator.communicate_vessel_to_leave_lock_complex(vessel, 0))
        assert calls == [("leave_lock_complex", None, (operator, 0), {})]

    def test_sail_out_removes_only_the_lock_specific_functions(self, operator):
        calls = []
        vessel = self.vessel_with_recorders(calls)
        unrelated = lambda *args, **kwargs: None
        unrelated_partial = functools.partial(unrelated, vessel=vessel)
        vessel.on_pass_edge_functions = [
            unrelated,
            functools.partial(operator.allow_vessel_to_sail_into_lock, vessel=vessel, waiting_area="wa"),
            functools.partial(operator.allow_vessel_to_be_locked, vessel=vessel),
            operator.allow_vessel_to_sail_out_of_lock,  # a plain (non-partial) registration is removed too
            unrelated_partial,
        ]

        drain(operator.communicate_vessel_to_sail_out_of_lock_chamber(vessel, 1))

        assert calls == [("sail_out", None, (operator, 1), {})]
        assert vessel.on_pass_edge_functions == [unrelated, unrelated_partial]


# ---------------------------------------------------------------------------
# instruct_vessel_to_wait_*
# ---------------------------------------------------------------------------
class TestInstructVesselToWaitInLockChamber:
    def test_no_delay_no_waiting_no_logging(self, operator, env):
        vessel = make_vessel(env)
        run(env, operator.instruct_vessel_to_wait_in_lock_chamber_before_sailing_out(vessel, 0))
        assert env.now == 0
        vessel.log_entry_v0.assert_not_called()

    def test_waits_and_logs(self, operator, env):
        vessel = make_vessel(env)
        run(env, operator.instruct_vessel_to_wait_in_lock_chamber_before_sailing_out(vessel, 10.0))

        assert env.now == 10
        assert messages(vessel.log_entry_v0) == [
            "Waiting for other vessels to leave lock start",
            "Waiting for other vessels to leave lock stop",
        ]
        assert vessel.log_entry_v0.call_args_list[0].args[1] == 0
        assert vessel.log_entry_v0.call_args_list[1].args[1] == 10
        assert vessel.log_entry_v0.call_args_list[0].args[3] == "geom_v"

    def test_interrupt_keeps_waiting_for_the_remainder(self, operator, env):
        vessel = make_vessel(env)
        process = env.process(operator.instruct_vessel_to_wait_in_lock_chamber_before_sailing_out(vessel, 10.0))

        def interrupter():
            yield env.timeout(4)
            process.interrupt()

        env.process(interrupter())
        env.run()
        assert env.now == 10


class TestInstructVesselToWaitInWaitingArea:
    def test_waits_for_delay(self, operator, env):
        vessel = make_vessel(env)
        run(env, operator.instruct_vessel_to_wait_in_waiting_area(vessel, 25.0))
        assert env.now == 25

    def test_no_delay(self, operator, env):
        vessel = make_vessel(env)
        run(env, operator.instruct_vessel_to_wait_in_waiting_area(vessel, 0))
        assert env.now == 0

    def test_interrupt_keeps_waiting_for_the_remainder(self, operator, env):
        vessel = make_vessel(env)
        process = env.process(operator.instruct_vessel_to_wait_in_waiting_area(vessel, 10.0))

        def interrupter():
            yield env.timeout(3)
            process.interrupt()

        env.process(interrupter())
        env.run()
        assert env.now == 10


# ---------------------------------------------------------------------------
# allow_vessel_to_sail_into_lock
# ---------------------------------------------------------------------------
class TestAllowVesselToSailIntoLock:
    @staticmethod
    def planning(operator, operation_index=3, direction=1):
        operator.lock_complex.vessel_planning = pd.DataFrame(
            [{"id": "v1", "operation_index": operation_index, "direction": direction}]
        )

    def test_does_nothing_when_chamber_is_not_next_up(self, operator, env):
        vessel = make_vessel(env)
        calls = []
        operator.communicate_vessel_to_sail_to_lock_chamber = recorder(calls, "sail_to_lock")
        with patch("_check_if_lock_chamber_is_next_lock_complex_object", return_value=False):
            run(env, operator.allow_vessel_to_sail_into_lock(("X", "Y"), "waiting_area", vessel=vessel))
        assert calls == []
        assert not hasattr(vessel, "request_to_enter_lock")

    @pytest.mark.parametrize(
        "close_before_laying_still, expected_order",
        [
            (False, ["sail_to_lock", "position", "close_between_arrivals"]),
            (True, ["sail_to_lock", "close_between_arrivals", "position"]),
        ],
    )
    def test_sequence_of_actions(self, operator, env, close_before_laying_still, expected_order):
        vessel = make_vessel(env)
        self.planning(operator, operation_index=3, direction=1)
        operator.close_gate_before_vessel_is_laying_still = close_before_laying_still
        calls = []
        operator.communicate_vessel_to_sail_to_lock_chamber = recorder(calls, "sail_to_lock")
        operator.communicate_vessel_to_sail_to_position_in_lock_chamber = recorder(calls, "position")
        operator.close_gate_between_arrivals_if_necessary = mock.MagicMock(
            side_effect=lambda *args, **kwargs: calls.append(("close_between_arrivals", None, args, kwargs))
        )

        with patch("_check_if_lock_chamber_is_next_lock_complex_object", return_value=True):
            run(env, operator.allow_vessel_to_sail_into_lock(("X", "Y"), "waiting_area", vessel=vessel))

        assert [c[0] for c in calls] == expected_order
        by_name = {c[0]: c for c in calls}
        assert by_name["sail_to_lock"][2] == ("waiting_area", vessel, 1)
        assert by_name["position"][2] == (vessel, 1)
        assert by_name["close_between_arrivals"][2] == (vessel, 1, 3)

    def test_vessel_claims_chamber_space(self, operator, env):
        vessel = make_vessel(env)
        self.planning(operator)
        operator.communicate_vessel_to_sail_to_lock_chamber = recorder([], "a")
        operator.communicate_vessel_to_sail_to_position_in_lock_chamber = recorder([], "b")
        operator.close_gate_between_arrivals_if_necessary = mock.MagicMock()

        with patch("_check_if_lock_chamber_is_next_lock_complex_object", return_value=True):
            run(env, operator.allow_vessel_to_sail_into_lock(("X", "Y"), "waiting_area", vessel=vessel))

        assert vessel.request_to_enter_lock.vessel is vessel
        assert operator.resource.count == 1
        assert operator.length.level == 200 - vessel.L


# ---------------------------------------------------------------------------
# allow_vessel_to_sail_out_of_lock
# ---------------------------------------------------------------------------
class TestAllowVesselToSailOutOfLock:
    EDGE = ("X", "Y")

    def prepare(self, operator, calls, initial_level=100):
        operator.length = simpy.Container(operator.env, capacity=200, init=initial_level)
        operator.lock_complex.vessel_planning = pd.DataFrame([{"id": "v1", "operation_index": 3, "direction": 1}])
        operator.communicate_vessel_to_sail_out_of_lock_chamber = recorder(calls, "sail_out")
        operator.prepare_next_lock_operation = mock.MagicMock(
            side_effect=lambda *args, **kwargs: calls.append(("prepare_next", None, args, kwargs))
        )
        operator.communicate_vessel_to_leave_lock_complex = recorder(calls, "leave")

    def scenario(self, operator, vessel, **kwargs):
        vessel.request_to_enter_lock = operator.resource.request()
        yield vessel.request_to_enter_lock
        yield from operator.allow_vessel_to_sail_out_of_lock(self.EDGE, vessel=vessel, **kwargs)

    def test_vessel_none_returns(self, operator, env):
        run(env, operator.allow_vessel_to_sail_out_of_lock(self.EDGE, vessel=None))
        assert env.now == 0

    def test_vessel_that_never_entered_returns(self, operator, env):
        calls = []
        self.prepare(operator, calls)
        run(env, operator.allow_vessel_to_sail_out_of_lock(self.EDGE, vessel=make_vessel(env)))
        assert calls == []

    def test_does_nothing_when_chamber_is_not_next_up(self, operator, env):
        calls = []
        self.prepare(operator, calls)
        vessel = make_vessel(env)
        with patch("_check_if_lock_chamber_is_next_lock_complex_object", return_value=False):
            run(env, self.scenario(operator, vessel))
        assert calls == []
        assert hasattr(vessel, "request_to_enter_lock")

    @pytest.mark.parametrize("passed_direction, expected_direction", [(None, 1), (0, 0)])
    def test_sequence_and_direction(self, operator, env, passed_direction, expected_direction):
        calls = []
        self.prepare(operator, calls)
        vessel = make_vessel(env)
        with patch("_check_if_lock_chamber_is_next_lock_complex_object", return_value=True):
            run(env, self.scenario(operator, vessel, direction=passed_direction))

        assert [c[0] for c in calls] == ["sail_out", "prepare_next", "leave"]
        assert calls[0][2] == (vessel, expected_direction)
        assert calls[1][2] == (3, expected_direction, vessel)
        assert calls[2][2] == (vessel, expected_direction)

    def test_request_is_released_and_attribute_removed(self, operator, env):
        self.prepare(operator, [])
        vessel = make_vessel(env)
        with patch("_check_if_lock_chamber_is_next_lock_complex_object", return_value=True):
            run(env, self.scenario(operator, vessel))
        assert operator.resource.count == 0
        assert not hasattr(vessel, "request_to_enter_lock")

    @pytest.mark.parametrize(
        "length, initial_level, expected_level",
        [
            (100.0, 100, 200),  # exact
            (99.95, 100, 200),  # rounding error: the remaining length is put back, so the chamber is exactly full
            (60.0, 100, 160),  # a genuinely different length is put back as is
        ],
    )
    def test_lock_length_is_restored(self, operator, env, length, initial_level, expected_level):
        self.prepare(operator, [], initial_level=initial_level)
        vessel = make_vessel(env)
        vessel.L = length
        with patch("_check_if_lock_chamber_is_next_lock_complex_object", return_value=True):
            run(env, self.scenario(operator, vessel))
        assert operator.length.level == expected_level


# ---------------------------------------------------------------------------
# allow_vessel_to_pass_waiting_area
# ---------------------------------------------------------------------------
class TestAllowVesselToPassWaitingArea:
    @staticmethod
    def prepare(operator, env, planned_start, vessels_in_operation=1, min_vessels=0):
        vessel = make_vessel(env)
        operator.min_vessels_in_operation = min_vessels
        operator.lock_complex.vessel_planning = pd.DataFrame(
            [
                {
                    "id": "v1",
                    "direction": 0,
                    "operation_index": 0,
                    "time_arrival_at_approach_point": ts(100),
                    "time_lock_operation_start": ts(planned_start),
                }
            ]
        )
        operator.lock_complex.operation_planning = pd.DataFrame(
            [{"lock_chamber": "lock", "operation_index": 0, "vessels": [vessel] * vessels_in_operation}]
        )
        calls = []
        operator.let_vessel_wait_for_available_lock_operation_in_waiting_area = recorder(calls, "wait_for_operation")
        operator.let_vessel_wait_for_other_vessels_in_waiting_area = recorder(calls, "wait_for_vessels")
        operator.communicate_vessel_to_start_approaching_lock_chamber = recorder(calls, "start_approaching")
        waiting_area = SimpleNamespace(distance_from_edge_start=10.0)
        return vessel, waiting_area, calls

    def go(self, operator, env, vessel, waiting_area):
        lock_chamber = SimpleNamespace(name="lock")
        with patch(
            "calculate_sailing_time_to_approach_point_and_lock_gate",
            return_value=(pd.Timedelta(seconds=100), None),
        ) as sailing:
            run(env, operator.allow_vessel_to_pass_waiting_area(vessel, lock_chamber, waiting_area))
        return sailing

    def test_waits_for_operation_when_vessel_would_arrive_early(self, operator, env):
        vessel, waiting_area, calls = self.prepare(operator, env, planned_start=500)
        sailing = self.go(operator, env, vessel, waiting_area)

        sailing.assert_called_once_with(operator, vessel, 0, 10.0)
        assert [c[0] for c in calls] == ["wait_for_operation", "start_approaching"]
        assert calls[0][2] == (vessel, waiting_area, pd.Timedelta(seconds=100))
        assert calls[1][2] == (vessel, waiting_area, 0)

    @pytest.mark.parametrize("planned_start", [100, 50])  # arrives on time or late: no stationary waiting
    def test_continues_directly_when_vessel_is_on_time(self, operator, env, planned_start):
        vessel, waiting_area, calls = self.prepare(operator, env, planned_start=planned_start)
        self.go(operator, env, vessel, waiting_area)
        assert [c[0] for c in calls] == ["start_approaching"]

    def test_does_not_wait_for_other_vessels_when_operation_is_full(self, operator, env):
        vessel, waiting_area, calls = self.prepare(operator, env, planned_start=50, vessels_in_operation=2, min_vessels=2)
        self.go(operator, env, vessel, waiting_area)
        assert "wait_for_vessels" not in [c[0] for c in calls]

    def test_waits_for_other_vessels_when_operation_is_not_full(self, operator, env):
        vessel, waiting_area, calls = self.prepare(operator, env, planned_start=50, vessels_in_operation=1, min_vessels=2)
        self.go(operator, env, vessel, waiting_area)

        assert [c[0] for c in calls] == ["wait_for_vessels", "start_approaching"]

        # whatever the argument order is, the call must map onto the method's real parameters
        _, _, args, kwargs = calls[0]
        signature = inspect.signature(IsLockChamberOperator.let_vessel_wait_for_other_vessels_in_waiting_area)
        bound = signature.bind(operator, *args, **kwargs)
        assert bound.arguments["vessel"] is vessel
        assert bound.arguments["waiting_area"] is waiting_area


# ---------------------------------------------------------------------------
# let_vessel_wait_for_available_lock_operation_in_waiting_area
# ---------------------------------------------------------------------------
class TestLetVesselWaitForAvailableLockOperation:
    @staticmethod
    def prepare(operator, env, planned_start):
        vessel = make_vessel(env)
        operator.lock_complex.vessel_planning = pd.DataFrame(
            [{"id": "v1", "operation_index": 1, "direction": 0, "time_lock_operation_start": ts(planned_start)}]
        )
        operator.lock_complex.operation_planning = pd.DataFrame(
            {"operation_index": [0, 1, 2], "status": ["processed", "unplanned", "unplanned"]}
        )
        return vessel, SimpleNamespace(distance_from_edge_start=10.0)

    @staticmethod
    def sailing_patch():
        # the vessel needs 100 s to reach the approach point
        return patch("calculate_sailing_time_to_approach_point_and_lock_gate", return_value=(pd.Timedelta(seconds=100), None))

    def test_waits_until_planned_start_and_updates_status(self, operator, env):
        vessel, waiting_area = self.prepare(operator, env, planned_start=500)
        with self.sailing_patch():
            run(env, operator.let_vessel_wait_for_available_lock_operation_in_waiting_area(vessel, waiting_area))

        assert env.now == 400  # 500 s planned start - 100 s sailing time
        assert messages(vessel.log_entry_v0) == ["Waiting for lock operation start", "Waiting for lock operation stop"]
        assert vessel.log_entry_v0.call_args_list[1].args[1] == 400
        status = operator.lock_complex.operation_planning["status"].tolist()
        assert status == ["processed", "planned", "unplanned"]

    def test_no_waiting_when_vessel_is_on_time(self, operator, env):
        vessel, waiting_area = self.prepare(operator, env, planned_start=100)
        with self.sailing_patch():
            run(env, operator.let_vessel_wait_for_available_lock_operation_in_waiting_area(vessel, waiting_area))

        assert env.now == 0
        vessel.log_entry_v0.assert_not_called()
        assert operator.lock_complex.operation_planning["status"].tolist() == ["processed", "unplanned", "unplanned"]

    def test_keeps_waiting_when_planned_start_is_postponed(self, operator, env):
        vessel, waiting_area = self.prepare(operator, env, planned_start=500)

        def master_postpones_operation():
            yield env.timeout(100)
            operator.lock_complex.vessel_planning.loc[0, "time_lock_operation_start"] = ts(700)

        env.process(master_postpones_operation())
        with self.sailing_patch():
            run(env, operator.let_vessel_wait_for_available_lock_operation_in_waiting_area(vessel, waiting_area))

        assert env.now == 600  # 400 s first, then another 200 s because the start moved to 700 s


# ---------------------------------------------------------------------------
# wait_for_other_vessels_to_start_lock_operation
# ---------------------------------------------------------------------------
class TestWaitForOtherVesselsToStartLockOperation:
    def test_waits_for_both_releases_of_its_own_vessel(self, operator, env):
        vessel = make_vessel(env)
        vessel.position_in_lock = "position"

        def releaser():
            yield env.timeout(2)
            yield operator.wait_for_other_vessels.put(SimpleNamespace(id="other"))  # not this vessel
            yield env.timeout(3)
            yield operator.wait_for_other_vessels.put(SimpleNamespace(id="v1"))
            yield env.timeout(3)
            yield operator.wait_for_levelling.put(SimpleNamespace(id="v1"))

        env.process(releaser())
        run(env, operator.wait_for_other_vessels_to_start_lock_operation(vessel))

        assert env.now == 8
        assert messages(vessel.log_entry_v0) == [
            "Waiting for other vessels to enter lock start",
            "Waiting for other vessels to enter lock stop",
        ]
        assert vessel.log_entry_v0.call_args_list[0].args[1] == 0
        assert vessel.log_entry_v0.call_args_list[1].args[1] == 5
        assert vessel.log_entry_v0.call_args_list[0].args[3] == "position"
        # the other vessel's token is still in the store
        assert [item.id for item in operator.wait_for_other_vessels.items] == ["other"]


# ---------------------------------------------------------------------------
# prepare_lock_operation
# ---------------------------------------------------------------------------
class TestPrepareLockOperation:
    @pytest.fixture
    def vessel(self, env):
        return SimpleNamespace(env=SimpleNamespace(process=mock.MagicMock()))

    @pytest.fixture(autouse=True)
    def operator_methods(self, operator):
        operator.convert_chamber = mock.MagicMock(return_value="convert_process")
        operator.open_gate = mock.MagicMock(return_value="open_process")

    @staticmethod
    def helpers(first=True, closed=False, levelling=False):
        gate_required_to_be_open = ts(1000)
        operation_time = pd.Timedelta(seconds=100)
        return (
            patch("_check_if_vessel_is_first_vessel", return_value=first),
            patch(
                "determine_if_gate_is_closed",
                return_value=(closed, gate_required_to_be_open, operation_time, levelling),
            ),
        )

    def call(self, operator, vessel, direction=0, **helper_kwargs):
        first_patch, closed_patch = self.helpers(**helper_kwargs)
        with first_patch as first, closed_patch as determine:
            delay = operator.prepare_lock_operation(3, direction, vessel)
        return delay, first, determine

    def test_nothing_to_do_when_gate_open_and_no_levelling_needed(self, operator, vessel):
        delay, _, _ = self.call(operator, vessel, closed=False, levelling=False)
        assert delay == 0.0
        vessel.env.process.assert_not_called()

    def test_nothing_to_do_for_non_first_vessel_when_gates_close_in_between_operations(self, operator, vessel):
        operator.closing_gate_in_between_operations = True
        delay, _, _ = self.call(operator, vessel, first=False, closed=False, levelling=True)
        assert delay == 0.0
        vessel.env.process.assert_not_called()

    @pytest.mark.parametrize("direction, expected_gate", [(0, "A"), (1, "B")])
    def test_closed_gate_without_levelling_is_opened_with_delay(self, operator, vessel, direction, expected_gate):
        delay, _, _ = self.call(operator, vessel, direction=direction, closed=True, levelling=False)

        assert delay == 900.0  # opening time 1000 s - 100 s operation time
        gate = operator.gate_A if expected_gate == "A" else operator.gate_B
        operator.open_gate.assert_called_once_with(gate, vessel, delay=900.0)
        vessel.env.process.assert_called_once_with("open_process")
        operator.convert_chamber.assert_not_called()

    @pytest.mark.parametrize(
        "direction, expected_level, closed, expected_close_gate",
        [(0, "A", False, True), (1, "B", False, True), (0, "A", True, False)],
    )
    def test_levelling_converts_chamber(self, operator, vessel, direction, expected_level, closed, expected_close_gate):
        delay, _, _ = self.call(operator, vessel, direction=direction, closed=closed, levelling=True)

        assert delay == 900.0
        operator.convert_chamber.assert_called_once_with(
            expected_level,
            1 - direction,
            close_gate=expected_close_gate,
            delay=900.0,
            time_gate_to_be_open=ts(1000) - pd.Timedelta(seconds=300),
        )
        vessel.env.process.assert_called_once_with("convert_process")
        operator.open_gate.assert_not_called()

    @pytest.mark.parametrize(
        "closing_between_arrivals, first, expected_between_arrivals",
        [(False, True, False), (False, False, False), (True, True, False), (True, False, True)],
    )
    def test_between_arrivals_flags_passed_to_gate_check(
        self, operator, vessel, closing_between_arrivals, first, expected_between_arrivals
    ):
        operator.closing_gate_in_between_arrivals = closing_between_arrivals
        _, _, determine = self.call(operator, vessel, first=first, closed=False, levelling=False)

        determine.assert_called_once_with(
            operator, 3, 0, vessel, first, expected_between_arrivals, new_operation=not expected_between_arrivals
        )


# ---------------------------------------------------------------------------
# prepare_next_lock_operation
# ---------------------------------------------------------------------------
class TestPrepareNextLockOperation:
    DIRECTION = 0
    @pytest.fixture
    def process(self, operator):
        process = mock.MagicMock()
        operator.env.process = process  # the operator may schedule on its own env ...
        return process

    @pytest.fixture
    def vessel(self, process):
        return SimpleNamespace(id="me", env=SimpleNamespace(process=process))

    @pytest.fixture(autouse=True)
    def operator_methods(self, operator):
        operator.close_gate = mock.MagicMock(return_value="close_process")
        operator.convert_chamber = mock.MagicMock(return_value="convert_process")

    @staticmethod
    def made_operation(vessel, last=True, closure_start=500):
        other = SimpleNamespace(id="other")
        return SimpleNamespace(
            vessels=[other, vessel] if last else [vessel, other],
            time_potential_lock_gate_closure_start=ts(closure_start),
        )

    @staticmethod
    def helpers(made_operation, next_operations=None, can_be_closed=False):
        if next_operations is None:
            next_operations = pd.DataFrame()
        return (
            patch("_get_operation_info", return_value=made_operation),
            patch("_get_lock_operation_to_and_from_node", return_value=("from_node", "to_node")),
            patch("_get_next_operations", return_value=next_operations),
            patch("determine_if_gate_can_be_closed", return_value=can_be_closed),
        )

    def run_it(self, operator, vessel, patches):
        with patches[0], patches[1] as to_from, patches[2], patches[3]:
            operator.prepare_next_lock_operation(3, self.DIRECTION, vessel)
        return to_from

    def test_only_the_last_vessel_triggers_anything(self, operator, vessel):
        patches = self.helpers(self.made_operation(vessel, last=False), can_be_closed=True)
        operator.closing_gate_in_between_operations = True
        to_from = self.run_it(operator, vessel, patches)

        to_from.assert_not_called()
        vessel.env.process.assert_not_called()

    @pytest.mark.parametrize(
        "closure_start, expected_delay",
        [(500, 500.0), (10, 120.0)],  # never closes sooner than the minimum delay
    )
    def test_closes_gate_after_last_vessel_when_closing_in_between_operations(
        self, operator, vessel, closure_start, expected_delay
    ):
        operator.closing_gate_in_between_operations = True
        patches = self.helpers(self.made_operation(vessel, closure_start=closure_start), can_be_closed=True)
        to_from = self.run_it(operator, vessel, patches)

        to_from.assert_called_once_with(operator, 1 - self.DIRECTION)
        # direction 0: the vessel sailed out through gate B
        operator.close_gate.assert_called_once_with(operator.gate_B, delay=expected_delay)
        vessel.env.process.assert_called_once_with("close_process")
        operator.convert_chamber.assert_not_called()

    def test_nothing_happens_when_gate_cannot_be_closed_and_next_operation_is_not_empty(self, operator, vessel):
        next_operations = pd.DataFrame({"vessels": [[vessel]], "time_gate_closing_start": [ts(300)]})
        patches = self.helpers(self.made_operation(vessel), next_operations=next_operations, can_be_closed=False)
        self.run_it(operator, vessel, patches)
        vessel.env.process.assert_not_called()

    def test_empty_next_operation_converts_chamber_after_closing_delay(self, operator, vessel):
        next_operations = pd.DataFrame({"vessels": [[]], "time_gate_closing_start": [ts(700)]})
        patches = self.helpers(self.made_operation(vessel), next_operations=next_operations, can_be_closed=False)
        self.run_it(operator, vessel, patches)

        operator.convert_chamber.assert_called_once_with(
            operation_index=4,
            new_level="to_node",
            vessel=None,
            close_gate=True,
            delay=700.0,
            direction=1,
        )
        vessel.env.process.assert_called_once_with("convert_process")
        operator.close_gate.assert_not_called()

    @pytest.mark.parametrize(
        "opening_stop_offset, expected_delay, expected_close_gate, gate_closed_separately",
        [
            # opening starts at 2000 s: 2000 - 60 s (operation duration) = 1940 s > 120 + 300 s -> close first, convert later
            (2300, 1940.0, False, True),
            # opening starts at 200 s: 140 s is not enough for closing and later converting -> convert right away
            (500, 120.0, True, False),
        ],
    )
    def test_empty_next_operation_with_gates_closed_in_between_operations(
        self, operator, vessel, opening_stop_offset, expected_delay, expected_close_gate, gate_closed_separately
    ):
        operator.closing_gate_in_between_operations = True
        next_operations = pd.DataFrame(
            {
                "vessels": [[], [vessel]],
                "time_gate_closing_start": [ts(0), ts(0)],
                "time_potential_lock_gate_opening_stop": [ts(0), ts(opening_stop_offset)],
            }
        )
        patches = self.helpers(self.made_operation(vessel), next_operations=next_operations, can_be_closed=False)
        with patch("calculate_time_to_open_gate", return_value=pd.Timedelta(seconds=60)) as duration:
            self.run_it(operator, vessel, patches)

        duration.assert_called_once_with(operator, 4, 1, ts(opening_stop_offset - 300))
        operator.convert_chamber.assert_called_once_with(
            operation_index=4,
            new_level="to_node",
            vessel=None,
            close_gate=expected_close_gate,
            delay=expected_delay,
            direction=1,
        )
        if gate_closed_separately:
            operator.close_gate.assert_called_once_with(operator.gate_B, delay=120.0)
        else:
            operator.close_gate.assert_not_called()


# ---------------------------------------------------------------------------
# allow_vessel_to_be_locked
# ---------------------------------------------------------------------------
class TestAllowVesselToBeLocked:
    @pytest.fixture(autouse=True)
    def planning(self, operator):
        operator.lock_complex.vessel_planning = pd.DataFrame([{"id": "v1", "operation_index": 3, "direction": 0}])

    @staticmethod
    def run_it(operator, env, vessel, is_last, departure_delay_s, next_up=True):
        calls = []
        operator.convert_chamber = recorder(calls, "convert_chamber")
        operator.wait_for_other_vessels_to_start_lock_operation = recorder(calls, "wait_for_others")
        operator.instruct_vessel_to_wait_in_lock_chamber_before_sailing_out = recorder(calls, "wait_to_sail_out")
        with patch("_check_if_lock_chamber_is_next_lock_complex_object", return_value=next_up), patch(
            "_check_if_vessel_is_last_vessel", return_value=is_last
        ), patch(
            "_get_vessel_departure_start_delay", return_value=pd.Timedelta(seconds=departure_delay_s)
        ):
            run(env, operator.allow_vessel_to_be_locked(("X", "Y"), vessel=vessel))
        return calls

    def test_does_nothing_when_chamber_is_not_next_up(self, operator, env):
        calls = self.run_it(operator, env, make_vessel(env), True, 0, next_up=False)
        assert calls == []

    @pytest.mark.parametrize(
        "gate_open_at_node, expected_direction, expected_next_node",
        [("A", 0, "B"), ("B", 1, "A")],
    )
    def test_last_vessel_levels_the_chamber_to_the_other_side(
        self, operator, env, gate_open_at_node, expected_direction, expected_next_node
    ):
        operator.gate_open_at_node = gate_open_at_node
        vessel = make_vessel(env)
        calls = self.run_it(operator, env, vessel, is_last=True, departure_delay_s=0)

        assert [c[0] for c in calls] == ["convert_chamber"]
        assert calls[0][2] == (expected_next_node, expected_direction)
        assert calls[0][3] == {"operation_index": 3, "vessel": vessel}

    def test_other_vessels_wait_for_the_last_vessel(self, operator, env):
        vessel = make_vessel(env)
        calls = self.run_it(operator, env, vessel, is_last=False, departure_delay_s=0)
        assert [c[0] for c in calls] == ["wait_for_others"]
        assert calls[0][2] == (vessel,)

    def test_positive_departure_delay_makes_vessel_wait_before_sailing_out(self, operator, env):
        vessel = make_vessel(env)
        calls = self.run_it(operator, env, vessel, is_last=True, departure_delay_s=45)
        assert [c[0] for c in calls] == ["convert_chamber", "wait_to_sail_out"]
        assert calls[1][2] == (vessel, 45.0)

    @pytest.mark.parametrize("delay_s", [0, -5])
    def test_no_waiting_without_positive_departure_delay(self, operator, env, delay_s):
        calls = self.run_it(operator, env, make_vessel(env), is_last=True, departure_delay_s=delay_s)
        assert "wait_to_sail_out" not in [c[0] for c in calls]


# ---------------------------------------------------------------------------
# convert_chamber
# ---------------------------------------------------------------------------
class TestConvertChamber:
    @pytest.fixture
    def calls(self, operator, env):
        calls = []
        operator.close_gate = recorder(calls, "close_gate", env)
        operator.level_lock = recorder(calls, "level_lock", env)
        operator.open_gate = recorder(calls, "open_gate", env)
        return calls

    @staticmethod
    def names(calls):
        return [c[0] for c in calls]

    @pytest.mark.parametrize("direction, close, open_", [(0, "A", "B"), (1, "B", "A")])
    def test_close_level_open_sequence(self, operator, env, calls, direction, close, open_):
        run(env, operator.convert_chamber("B", direction, close_gate=True))

        assert self.names(calls) == ["close_gate", "level_lock", "open_gate"]
        gates = {"A": operator.gate_A, "B": operator.gate_B}
        assert calls[0][2] == (gates[close],)
        assert calls[0][3] == {"delay": 0.0}
        assert calls[1][2] == ("B", direction)
        assert calls[1][3]["operation_index"] is None
        assert pd.isna(calls[1][3]["time_gate_to_be_open"])
        assert calls[2][2] == (gates[open_],)

    def test_delay_is_waited_before_closing(self, operator, env, calls):
        run(env, operator.convert_chamber("B", 0, delay=30.0, close_gate=True))
        assert calls[0][0] == "close_gate"
        assert calls[0][1] == 30
        assert calls[0][3] == {"delay": 0}

    def test_gate_is_not_closed_when_close_gate_is_false(self, operator, env, calls):
        run(env, operator.convert_chamber("B", 0, close_gate=False))
        assert self.names(calls) == ["level_lock", "open_gate"]
        assert all_released(operator)

    def test_close_gate_none_waits_for_delay_and_then_closes(self, operator, env, calls):
        run(env, operator.convert_chamber("B", 0, delay=20.0, close_gate=None))
        assert self.names(calls) == ["close_gate", "level_lock", "open_gate"]
        assert calls[0][1] == 20

    def test_waits_while_another_process_uses_the_lock(self, operator, env, calls):
        def other_process():
            with operator.levelling.resource.request() as request:
                yield request
                yield env.timeout(40)

        env.process(other_process())
        run(env, operator.convert_chamber("B", 0, close_gate=False))
        assert calls[0][0] == "level_lock"
        assert calls[0][1] == 40

class TestConvertChamberWithOperation:
    """convert_chamber with an operation index converts planning times with datetime.timestamp(),
    so these tests run on an environment that starts at a realistic time."""

    @pytest.fixture
    def env(self):
        return simpy.Environment(initial_time=BASE)

    @pytest.fixture
    def calls(self, operator, env):
        calls = []
        operator.close_gate = recorder(calls, "close_gate", env)
        operator.level_lock = recorder(calls, "level_lock", env)
        operator.open_gate = recorder(calls, "open_gate", env)
        return calls

    @staticmethod
    def names(calls):
        return [c[0] for c in calls]

    def test_operation_marks_processed_and_liberates_waiting_vessels(self, operator, env, calls):
        vessels = [SimpleNamespace(id="v1"), SimpleNamespace(id="v2"), SimpleNamespace(id="v3")]
        info = pd.Series({"vessels": vessels, "time_gate_closing_start": T(50)}, name=0)
        operator.lock_complex.operation_planning = pd.DataFrame({"status": ["planned"]}, index=[0])

        with patch("_get_operation_info", return_value=info):
            run(env, operator.convert_chamber("B", 0, operation_index=0, close_gate=True))

        assert operator.lock_complex.operation_planning.loc[0, "status"] == "processed"
        # all vessels except the last one (the one that initiated the conversion) were waiting and are liberated
        assert operator.wait_for_other_vessels.items == vessels[:2]
        assert operator.wait_for_levelling.items == vessels[:2]
        # without an explicit delay, the chamber waits until the planned gate closing time
        assert calls[0][0] == "close_gate"
        assert calls[0][1] - BASE == 50
        assert calls[1][3]["operation_index"] == 0

    @pytest.mark.parametrize("entry_stop, gate_closed", [(10, True), (100, False)])
    def test_gate_closing_before_vessel_lays_still(self, operator, env, calls, entry_stop, gate_closed):
        operator.close_gate_before_vessel_is_laying_still = True
        vessel = make_vessel(env)
        operator.lock_complex.vessel_planning = pd.DataFrame([{"id": "v1", "time_lock_entry_stop": T(entry_stop)}])
        operator.lock_complex.operation_planning = pd.DataFrame({"status": ["planned"]}, index=[0])
        info = pd.Series({"vessels": [vessel], "time_gate_closing_start": T(50)}, name=0)

        with patch("_get_operation_info", return_value=info):
            run(env, operator.convert_chamber("B", 0, operation_index=0, vessel=vessel, close_gate=None))

        # the gate may only be closed when the vessel has entered (entry stop) before the planned closing time
        assert ("close_gate" in self.names(calls)) is gate_closed
        assert self.names(calls)[-2:] == ["level_lock", "open_gate"]


# ---------------------------------------------------------------------------
# close_gate
# ---------------------------------------------------------------------------
class TestCloseGate:
    def test_closes_gate_after_delay_and_logs(self, operator, env):
        run(env, operator.close_gate(operator.gate_A, delay=20.0))

        assert env.now == 320
        start, stop = operator.log_entry_v0.call_args_list
        assert start.args[:3] == ("Lock gate closing start", 20, "A")
        assert stop.args[:3] == ("Lock gate closing stop", 320, "A")
        gate_start, gate_stop = operator.gate_A.log_entry_v0.call_args_list
        assert gate_start.args == ("Closing start", 20, 1, "geom_lock")
        assert gate_stop.args == ("Closing stop", 320, 0, "geom_lock")

    @pytest.mark.parametrize(
        "gate_open_at_node, a_open, b_open",
        [("A", False, True), ("B", True, False)],
    )
    def test_marks_the_gate_on_the_levelled_side_closed(self, operator, env, gate_open_at_node, a_open, b_open):
        operator.gate_open_at_node = gate_open_at_node
        run(env, operator.close_gate(operator.gate_A if gate_open_at_node == "A" else operator.gate_B))
        assert operator.gate_A_open is a_open
        assert operator.gate_B_open is b_open

    def test_releases_all_lock_elements(self, operator, env):
        run(env, operator.close_gate(operator.gate_A))
        assert all_released(operator)

    def test_waits_until_all_lock_elements_are_free(self, operator, env):
        def other_process():
            with operator.gate_B.resource.request() as request:
                yield request
                yield env.timeout(20)

        env.process(other_process())
        run(env, operator.close_gate(operator.gate_A))

        assert operator.log_entry_v0.call_args_list[0].args[1] == 20
        assert env.now == 320

    def test_interrupt_does_not_shorten_closing(self, operator, env):
        process = env.process(operator.close_gate(operator.gate_A))

        def interrupter():
            yield env.timeout(100)
            process.interrupt()

        env.process(interrupter())
        env.run()
        assert env.now == 300

    def test_vessels_in_chamber_are_logged_as_waiting(self, operator, env):
        user = make_vessel(env, "user")

        def scenario():
            request = operator.resource.request()
            request.vessel = user
            yield request
            yield from operator.close_gate(operator.gate_A)

        run(env, scenario())

        assert messages(user.log_entry_v0) == ["Waiting for lock gate closing start", "Waiting for lock gate closing stop"]
        assert user.log_entry_v0.call_args_list[0].args[3] == "geom_v"

    def test_salinity_is_calculated_when_available(self, operator, env):
        operator.has_salinity = True
        with patch("calculate_lock_salinity_and_saltmass") as salinity:
            run(env, operator.close_gate(operator.gate_A))
        salinity.assert_called_once_with(operator)


# ---------------------------------------------------------------------------
# close_gate_between_arrivals_if_necessary
# ---------------------------------------------------------------------------
class TestCloseGateBetweenArrivals:
    @pytest.fixture
    def vessel(self):
        return SimpleNamespace(id="v1", env=SimpleNamespace(now=0, process=mock.MagicMock()))

    @pytest.fixture(autouse=True)
    def planning(self, operator):
        operator.lock_complex.vessel_planning = pd.DataFrame(
            [{"id": "v1", "time_potential_lock_gate_closure_start": ts(200)}]
        )
        operator.close_gate = mock.MagicMock(return_value="close_process")

    @pytest.mark.parametrize(
        "close_before_laying_still, direction, expected_gate, expected_delay",
        [(True, 0, "A", 200.0), (True, 1, "B", 200.0), (False, 0, "A", 0.0)],
    )
    def test_closes_gate_when_allowed(
        self, operator, vessel, close_before_laying_still, direction, expected_gate, expected_delay
    ):
        operator.close_gate_before_vessel_is_laying_still = close_before_laying_still
        with patch("determine_if_gate_can_be_closed", return_value=True) as can_close:
            operator.close_gate_between_arrivals_if_necessary(vessel, direction, 3)

        can_close.assert_called_once_with(operator, vessel, direction, 3, True)
        gate = operator.gate_A if expected_gate == "A" else operator.gate_B
        operator.close_gate.assert_called_once_with(gate, delay=expected_delay)
        vessel.env.process.assert_called_once_with("close_process")

    def test_does_nothing_when_gate_cannot_be_closed(self, operator, vessel):
        with patch("determine_if_gate_can_be_closed", return_value=False):
            operator.close_gate_between_arrivals_if_necessary(vessel, 0, 3)
        operator.close_gate.assert_not_called()
        vessel.env.process.assert_not_called()


# ---------------------------------------------------------------------------
# level_lock
# ---------------------------------------------------------------------------
class TestLevelLock:
    def test_levels_and_logs(self, operator, env):
        with patch("calculate_levelling_time", return_value=(60.0, None, None)) as calc:
            run(env, operator.level_lock("B", 0, operation_index=2))

        assert env.now == 60
        assert operator.gate_open_at_node == "B"
        start, stop = operator.log_entry_v0.call_args_list
        assert start.args[:3] == ("Lock levelling start", 0, "A")  # still the old level
        assert stop.args[:3] == ("Lock levelling stop", 60, "B")
        assert all_released(operator)

        args, kwargs = calc.call_args
        assert args == (operator, 0, 0)
        assert kwargs["wlev_init"] is None
        assert kwargs["operation_index"] == 2
        assert pd.isna(kwargs["time_gate_to_be_open"])

    def test_initial_water_level_is_taken_from_time_series(self, operator, env):
        operator.time = pd.date_range(datetime.datetime.fromtimestamp(0), periods=5, freq="10s")
        operator.water_level = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        def scenario():
            yield env.timeout(10)
            yield from operator.level_lock("B", 0)

        with patch("calculate_levelling_time", return_value=(0.0, None, None)) as calc:
            run(env, scenario())

        assert calc.call_args.kwargs["wlev_init"] == 2.0

    def test_vessels_in_chamber_are_logged_as_waiting(self, operator, env):
        user = make_vessel(env, "user")

        def scenario():
            request = operator.resource.request()
            request.vessel = user
            yield request
            yield from operator.level_lock("B", 0)

        with patch("calculate_levelling_time", return_value=(5.0, None, None)):
            run(env, scenario())

        assert messages(user.log_entry_v0) == ["Waiting for lock levelling start", "Waiting for lock levelling stop"]

    def test_interrupt_does_not_shorten_levelling(self, operator, env):
        with patch("calculate_levelling_time", return_value=(60.0, None, None)):
            process = env.process(operator.level_lock("B", 0))

            def interrupter():
                yield env.timeout(20)
                process.interrupt()

            env.process(interrupter())
            env.run()
        assert env.now == 60


# ---------------------------------------------------------------------------
# open_gate
# ---------------------------------------------------------------------------
class TestOpenGate:
    @pytest.mark.parametrize("gate_name, a_open, b_open", [("A", True, False), ("B", False, True)])
    def test_opens_gate_and_logs(self, operator, env, gate_name, a_open, b_open):
        operator.gate_A_open = False
        operator.gate_B_open = False
        gate = operator.gate_A if gate_name == "A" else operator.gate_B

        run(env, operator.open_gate(gate))

        assert env.now == 300
        assert operator.gate_open_at_node == gate_name
        assert operator.gate_A_open is a_open
        assert operator.gate_B_open is b_open
        assert all_released(operator)
        start, stop = operator.log_entry_v0.call_args_list
        assert start.args[:3] == ("Lock gate opening start", 0, gate_name)
        assert stop.args[:3] == ("Lock gate opening stop", 300, gate_name)
        gate_start, gate_stop = gate.log_entry_v0.call_args_list
        assert gate_start.args == ("Opening start", 0, 0, "geom_lock")
        assert gate_stop.args == ("Opening stop", 300, 1, "geom_lock")

    def test_delay_postpones_opening(self, operator, env):
        run(env, operator.open_gate(operator.gate_B, delay=50.0))
        assert operator.log_entry_v0.call_args_list[0].args[1] == 50
        assert env.now == 350

    def test_interrupt_with_cause_adds_to_delay_when_vessel_is_given(self, operator, env):
        vessel = make_vessel(env)
        process = env.process(operator.open_gate(operator.gate_B, vessel=vessel, delay=10.0))

        def interrupter():
            yield env.timeout(4)
            process.interrupt("5")  # the master communicates an additional 5 s delay

        env.process(interrupter())
        env.run()
        # 10 s - 4 s elapsed + 5 s extra = 11 s, so waiting ends at 15 s, then 300 s of opening
        assert env.now == 315

    def test_interrupt_cause_is_ignored_without_vessel(self, operator, env):
        process = env.process(operator.open_gate(operator.gate_B, delay=10.0))

        def interrupter():
            yield env.timeout(4)
            process.interrupt("5")

        env.process(interrupter())
        env.run()
        assert env.now == 310

    def test_vessels_in_chamber_are_logged_as_waiting(self, operator, env):
        user = make_vessel(env, "user")

        def scenario():
            request = operator.resource.request()
            request.vessel = user
            yield request
            yield from operator.open_gate(operator.gate_B)

        run(env, scenario())
        assert messages(user.log_entry_v0) == ["Waiting for lock gate opening start", "Waiting for lock gate opening stop"]

    def test_salinity_is_calculated_after_opening(self, operator, env):
        operator.has_salinity = True
        with patch("calculate_lock_salinity_and_saltmass") as salinity:
            run(env, operator.open_gate(operator.gate_B))
        salinity.assert_called_once_with(operator)
