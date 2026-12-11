"""Shared test data builders."""
import numpy as np
import xarray as xr

T0 = np.datetime64("2020-01-01T00:00", "ns")
TIMES = T0 + np.arange(6) * np.timedelta64(1, "h")  # 00:00 ... 05:00


def make_dataset(extra_vars=None):
    """Two stations (A, B), six hourly timesteps."""
    data_vars = {
        "Water level": (("STATION", "TIME"), np.array([np.arange(6.0), 10 + np.arange(6.0)])),
        "Nautical depth": (("STATION", "TIME"), np.array([[10.0] * 6, [20.0] * 6])),
        "Current velocity": (("STATION", "TIME"), np.array([np.arange(6.0) * 0.1, np.arange(6.0) * 0.2])),
    }
    data_vars.update(extra_vars or {})
    return xr.Dataset(data_vars, coords={"STATION": ["A", "B"], "TIME": TIMES})


def load(manager, ds):
    """Populate a manager the same way HydrodynamicData.__init__ does."""
    manager.hydrodynamic_data = ds
    accepted = ["Water level", "Current velocity", "Current direction",
                "Nautical depth", "Salinity", "Temperature"]
    avail = {v: ds[v].values if v in ds.data_vars else None for v in accepted}
    manager.station_data_cache = {
        st: {v: (vals[i] if vals is not None else None) for v, vals in avail.items()}
        for i, st in enumerate(ds["STATION"].values)
    }
    manager.cached_parameters = list(avail)
    return manager
