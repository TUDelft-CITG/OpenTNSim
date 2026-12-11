"""Tests for the planning helpers in opentnsim.lock.utils that are mocked in the other lock tests."""

from types import SimpleNamespace

import pandas as pd

from opentnsim.lock.utils import _update_lock_vessel_planning


def test_update_lock_vessel_planning_sets_values_and_rounds_timedeltas():
    vessel_planning = pd.DataFrame({"delay": [pd.Timedelta(0)], "status": ["planned"]}, index=[3])
    lock_chamber = SimpleNamespace(lock_complex=SimpleNamespace(vessel_planning=vessel_planning))

    _update_lock_vessel_planning(
        lock_chamber,
        3,
        {"delay": pd.Timedelta("1s 123456789ns"), "status": "approaching", "unknown_column": 1},
    )

    # timedeltas are rounded to microseconds, unknown columns are skipped
    assert vessel_planning.loc[3, "delay"] == pd.Timedelta("1s 123457us")
    assert vessel_planning.loc[3, "status"] == "approaching"
    assert "unknown_column" not in vessel_planning.columns
