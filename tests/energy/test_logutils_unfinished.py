"""Energy attributes of an event table with events that did not finish."""

from types import SimpleNamespace

import pandas as pd
import shapely

from opentnsim.energy.logutils import add_energy_attributes_to_eventtable


def test_add_energy_attributes_skips_unfinished_events():
    """An event without stop location/time (the simulation ended before it finished) has no edge,
    so there is nothing to compute. It must be skipped instead of raising an error."""
    eventtable = pd.DataFrame(
        {
            "object id": ["vessel-1"],
            "object name": ["Vessel 1"],
            "main activity name": ["Sailing from node A to node B"],
            "subactivity name": [""],
            "start location": [shapely.geometry.Point(0, 0)],
            "stop location": [None],
            "start time": [pd.Timestamp("2025-01-01 00:00:00")],
            "stop time": [pd.NaT],
            "distance (m)": [None],
            "duration (s)": [None],
            "edge": [None],
        }
    )
    objs = [SimpleNamespace(id="vessel-1", name="Vessel 1")]

    result = add_energy_attributes_to_eventtable(eventtable, objs)

    assert len(result) == 1
    assert result["stop location"].iloc[0] is None
