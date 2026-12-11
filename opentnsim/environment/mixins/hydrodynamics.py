import numpy as np
import xarray as xr
from opentnsim.core import SimpyObject


class HydrodynamicDataManager:
    """
    Singleton class to manage hydrodynamic data.
    This class ensures that hydrodynamic data is loaded only once
    and can be accessed globally.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.hydrodynamic_data = None
            cls._instance.hydrodynamic_times = None
            cls._instance.hydrodynamic_times_ns = None

        # Ensure caches exist, including for older instances
        if not hasattr(cls._instance, "station_cache"):
            cls._instance.station_cache = {}

        if not hasattr(cls._instance, "station_data_cache"):
            cls._instance.station_data_cache = {}

        return cls._instance

    def _get_array(self, name):
        """Get a (small) variable or coordinate, e.g. "TIME" or "STATION", as numpy array."""
        return np.asarray(self.hydrodynamic_data[name])

    def _get_station_row(self, hydrodynamic_property, station_index):
        """Get the data of one property at one station as numpy array.

        The station is selected before the conversion, so a lazily loaded
        dataset only reads the data of that station."""
        return np.asarray(self.hydrodynamic_data[hydrodynamic_property][station_index])

    def _require_station_index(self, node):
        """Get the station index of a node, raise a KeyError if it is not available."""
        station_index = self._get_station_index_of_hydrodynamic_data(node)

        if station_index is None:
            raise KeyError(
                f"Station '{node}' not found in hydrodynamic data."
            )

        return station_index

    def get_station_data(self, station, parameter):
        """
        Get a hydrodynamic time series for a station.

        Parameters
        ----------
        station : str
            Station name.
        parameter : str
            Hydrodynamic property, e.g. "Water level",
            "Nautical depth", "Current velocity", or "Salinity".

        Returns
        -------
        np.ndarray
            Time series for the requested property.
        """

        if self.hydrodynamic_data is None:
            return np.array([])

        if parameter in self.cached_parameters:
            if station not in self.station_data_cache:
                raise KeyError(
                    f"No hydrodynamic data cached for station '{station}'."
                )

            return self.station_data_cache[station][parameter]

        # Fallback for properties not included in the cache
        station_index = self._require_station_index(station)

        return self._get_station_row(parameter.title(), station_index)

    def get_water_level(self, station):
        """Get the water level time series for a station."""
        return self.get_station_data(station, "Water level")

    def get_mbl(self, station):
        """Get the nautical depth (MBL) time series for a station."""
        return self.get_station_data(station, "Nautical depth")

    def get_water_depth(self, station, start_index=None, end_index=None):
        """
        Get water depth (water level minus nautical depth).

        Optionally restrict the result to a time interval using indices.
        """

        water_level = self.get_water_level(station)
        mbl = self.get_mbl(station)

        if start_index is not None or end_index is not None:
            water_level = water_level[start_index:end_index]
            mbl = mbl[start_index:end_index]

        return water_level - mbl

    def get_station_time_slice(
        self,
        station,
        parameter,
        start_index,
        end_index,
    ):
        """Get a time slice of a station's hydrodynamic data."""

        return self.get_station_data(
            station, parameter
        )[start_index:end_index]

    def get_time_array(self):
        """Get timestamps as integer nanoseconds since Unix epoch."""

        if self.hydrodynamic_data is None:
            return np.array([], dtype=np.int64)

        if self.hydrodynamic_times is None:
            self.hydrodynamic_times = self._get_array(
                "TIME"
            ).astype("datetime64[ns]")

        if self.hydrodynamic_times_ns is None:
            self.hydrodynamic_times_ns = (
                self.hydrodynamic_times.astype(np.int64)
            )

        return self.hydrodynamic_times_ns

    def get_time_slice(self, start_index, end_index):
        """Get timestamps between two indices, in datetime64[ns]."""

        return self.get_time_array()[
            start_index:end_index
        ].astype("datetime64[ns]")

    def _get_station_index_of_hydrodynamic_data(self, node):
        """Get the station index of a node in the hydrodynamic data."""

        if self.hydrodynamic_data is None:
            return None

        indices = np.flatnonzero(self._get_array("STATION") == node)

        if len(indices) == 0:
            return None

        return int(indices[0])

    def _get_hydrodynamic_data_value(self, time, node, hydrodynamic_property):
        """Gets the interpolated value of a hydrodynamic property at a certain time and node

        Outside the time range of the data the first/last value is used.

        Parameters
        ----------
        time : np.datetime64
            the time
        node : str
            the node name in the graph
        hydrodynamic_property : str
            the hydrodynamic property: "Water level", "Current velocity", "Salinity"

        Returns
        -------
        value : float
            the interpolated value of a hydrodynamic property at the specified time and node
        """
        if self.hydrodynamic_data is None:
            return np.nan

        return self._get_interpolated_hydrodynamic_series(
            time, node, hydrodynamic_property, allow_extrapolation=True
        )[0]

    def get_water_depth_at_simulation_time(
        self,
        node,
        simulation_time,
    ):
        """
        Get MBL, water level and available water depth at the
        nearest hydrodynamic timestamp to a simulation time.

        Parameters
        ----------
        node : str
            Graph node identifying the hydrodynamic station.
        simulation_time : float
            Simulation time in seconds since the Unix epoch.

        Returns
        -------
        tuple
            MBL, water level, available water depth.
        """

        station = self.station_cache.get(node)

        if station is None:
            return np.nan, np.nan, np.nan

        water_level_array = self.station_data_cache[station]['Water level']
        mbl_array = self.station_data_cache[station]['Nautical depth']

        # Convert simulation time to integer nanoseconds
        current_time_ns = simulation_time_to_datetime64(
            simulation_time
        ).astype(np.int64)

        # Get cached integer timestamps
        time_array = self.get_time_array()

        if len(time_array) == 0:
            raise ValueError("No hydrodynamic timestamps available.")

        # Find nearest timestamp
        time_index = get_nearest_time_index(time_array, current_time_ns)

        water_level = water_level_array[time_index]
        MBL = mbl_array[time_index]

        return MBL, water_level, water_level - MBL

    def _get_time_index_of_hydrodynamic_data(self, time):
        """Gets the time index in the hydrodynamic data closest to a time

        Parameters
        ----------
        time : np.datetime64
            the time

        Returns
        -------
        time_index : int
            the time index of the hydrodynamic data closest to the time
        """
        if self.hydrodynamic_data is None:
            return None

        return get_nearest_time_index(self._get_array("TIME"), time)

    def _get_hydrodynamic_data_series(self, time, node, hydrodynamic_property):
        """Gets the time series of a hydrodynamic property at a certain node from a certain time onwards

        Parameters
        ----------
        time : np.datetime64
            the time
        node : str
            the node name in the graph
        hydrodynamic_property : str
            the hydrodynamic property: "Water level", "Current velocity", "Salinity" (if included in the hydrodynamic data)

        Returns
        -------
        series : float
            the time series of a hydrodynamic property at the specified node from the specified time onwards
        """
        if self.hydrodynamic_data is None:
            return np.array([])

        # determine the time_index and station_index
        time_index = self._get_time_index_of_hydrodynamic_data(time)
        station_index = self._require_station_index(node)

        return self._get_station_row(
            hydrodynamic_property, station_index
        )[time_index:].copy()

    def _get_interpolated_hydrodynamic_series(
            self,
            target_times,
            node,
            hydrodynamic_property,
            allow_extrapolation=False,
    ):
        """
        Interpolates a hydrodynamic time series onto a new set of timestamps.

        Parameters
        ----------
        target_times : np.ndarray of np.datetime64
            The timestamps to interpolate to
        node : str
            Node name in the graph
        hydrodynamic_property : str
            Property name (e.g. "Water level", "Current velocity", "Salinity")
        allow_extrapolation : bool, optional
            If False (default), raises an error when target_times fall outside the original
            range. If True, the first/last value is used outside the range.

        Returns
        -------
        interpolated_series : np.ndarray
            Interpolated values at target_times
        """
        if self.hydrodynamic_data is None:
            return np.array([])

        station_index = self._require_station_index(node)

        return np.atleast_1d(
            interpolate_in_time(
                self._get_array("TIME"),
                self._get_station_row(hydrodynamic_property, station_index),
                target_times,
                allow_extrapolation=allow_extrapolation,
            )
        )


# This import is placed after the manager on purpose: opentnsim.environment.utils imports
# HydrodynamicDataManager from this module (circular import).
from opentnsim.environment.utils import (
    ACCEPTED_HYDRODYNAMIC_VARIABLES,
    build_station_data_cache,
    check_hydrodynamic_data_coordinates,
    check_hydrodynamic_data_variables,
    check_hydrodynamic_data_temporal_coverage,
    get_nearest_time_index,
    interpolate_in_time,
    precompute_station_mapping,
    simulation_time_to_datetime64,
    transpose_data_in_accepted_order,
)


class HydrodynamicData(SimpyObject):

    def __init__(self, hydrodynamic_data: xr.Dataset, *args, **kwargs):

        super().__init__(*args, **kwargs)

        if not hasattr(self.env, 'graph'):
            raise NotImplementedError(
                "A graph needs to be added to the environment"
            )

        check_hydrodynamic_data_coordinates(hydrodynamic_data)
        check_hydrodynamic_data_variables(hydrodynamic_data)
        check_hydrodynamic_data_temporal_coverage(
            self.env, hydrodynamic_data
        )

        hydrodynamic_data = transpose_data_in_accepted_order(
            hydrodynamic_data
        )

        self.env.hydrodynamics = True

        hydro_manager = HydrodynamicDataManager()

        hydro_manager.hydrodynamic_data = hydrodynamic_data

        # The manager is a singleton: forget the timestamps of previously loaded data
        hydro_manager.hydrodynamic_times = None
        hydro_manager.hydrodynamic_times_ns = None

        # Precompute time array
        hydro_manager.time_array = (
            hydrodynamic_data["TIME"].values
            .astype("datetime64[ns]")
            .astype(np.int64)
        )

        hydro_manager.station_data_cache = build_station_data_cache(
            hydrodynamic_data
        )

        hydro_manager.cached_parameters = list(
            ACCEPTED_HYDRODYNAMIC_VARIABLES
        )

        # Precompute node-to-station mapping
        precompute_station_mapping(
            hydro_manager,
            self.env.graph
        )
