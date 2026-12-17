import numpy as np
import pandas as pd
from opentnsim.core.utils import create_object, create_distribution
from utils.assignment_functions import generate_seed
import hashlib


# ---------------------------------------------------------------------------
# Hard limit on the vessel draught [m]
# ---------------------------------------------------------------------------
# Enforced twice: the T_loaded / T_unloaded distributions are capped at this
# value (draught_distribution) and the arrival draught T is clipped to it
# (calculate_draught).
MAX_DRAUGHT = 15.0


# ---------------------------------------------------------------------------
# Product tanker classes
# ---------------------------------------------------------------------------
# dwt       : representative deadweight tonnage [t] (midpoint of the typical range)
# L         : triangular (low, mode, high) length over all [m]
# B         : (min, max) beam [m], used as normal(mean=midpoint, std=range/6)
# T_loaded / T_unloaded : triangular (low, mode, high) draught [m]; the ranges
#             are the typical loaded / ballast draught of the class, the mode
#             is the midpoint of the range.
# p_loading : probability that a vessel of the class arrives to LOAD cargo
#             (loading=True); 1 - p_loading arrives to discharge. Coastal
#             vessels mostly load (but mixed), then a gradual transition to
#             discharging (gp, handysize, mr), and lr1 / lr2 only discharge.
#             Together with the fleet shares below, the probabilities are
#             calibrated such that the expected imported volume (discharged)
#             is exactly 2 times the exported volume (loaded).
#
# Typical DWT ranges: coastal 3,000-10,000 / gp 10,000-20,000 /
# handysize 20,000-40,000 / mr 40,000-55,000 / lr1 55,000-80,000 /
# lr2 80,000-120,000 t.
# The mode of L follows the density of the inbound / outbound draught-length
# figure (flat between ~90 and ~145 m, the large stack of vessels at ~183 m,
# the few large vessels at ~244-248 m).
VESSEL_SPECS = {
    "coastal":   {"dwt": 6_500,   "L": (90, 115, 140),    "B": (13, 21),
                  "T_loaded": (5.5, 6.75, 8.0),    "T_unloaded": (3.5, 4.5, 5.5),
                  "p_loading": 0.75},
    "gp":        {"dwt": 15_000,  "L": (120, 145, 165),   "B": (20, 27),
                  "T_loaded": (7.8, 8.9, 10.0),    "T_unloaded": (4.5, 5.5, 6.5),
                  "p_loading": 0.55},
    "handysize": {"dwt": 30_000,  "L": (155, 175, 182),   "B": (23, 32),
                  "T_loaded": (9.5, 10.85, 12.2),  "T_unloaded": (5.5, 6.5, 7.5),
                  "p_loading": 0.30},
    "mr":        {"dwt": 47_500,  "L": (177, 183.5, 189), "B": (29, 32),
                  "T_loaded": (11.0, 12.25, 13.5), "T_unloaded": (6.5, 7.5, 8.5),
                  "p_loading": 0.20},
    "lr1":       {"dwt": 67_500,  "L": (200, 215, 229),   "B": (32, 33),
                  "T_loaded": (12.5, 13.6, 14.7),  "T_unloaded": (7.5, 8.5, 9.5),
                  "p_loading": 0.0},
    "lr2":       {"dwt": 100_000, "L": (230, 245, 250),   "B": (42, 44),
                  "T_loaded": (13.5, 14.5, 15.5),  "T_unloaded": (8.0, 9.0, 10.0),
                  "p_loading": 0.0},
    # Suezmax-size vessels (L ~274-278 m in the figure, outside the lr2 range of
    # 230-250 m): arrive loaded (draught capped at MAX_DRAUGHT), leave in ballast
    # (8.8-11.2 m in the figure). Only discharging.
    "suezmax":   {"dwt": 150_000, "L": (270, 275, 280),   "B": (46, 48),
                  "T_loaded": (14.0, 14.6, 15.0),  "T_unloaded": (8.5, 9.5, 11.0),
                  "p_loading": 0.0},
}


# ---------------------------------------------------------------------------
# Anchors for the parameters that are interpolated on DWT
# ---------------------------------------------------------------------------
# Values of the previous fleet (coaster, handysize, panamax, aframax, suezmax,
# vlcc) at their typical DWT. The parameters of the new classes are linearly
# interpolated between these anchors (np.interp) at the DWT of the class.
ANCHOR_DWT = [5_000, 35_000, 70_000, 110_000, 160_000, 300_000]

# triangular (low, mode, high) per anchor
ANCHOR_CB = {
    "low":  [0.78, 0.78, 0.80, 0.80, 0.81, 0.82],
    "mode": [0.81, 0.81, 0.825, 0.825, 0.835, 0.84],
    "high": [0.84, 0.84, 0.85, 0.85, 0.86, 0.86],
}
ANCHOR_CARGO_RATE = {   # loading and discharge rate
    "low":  [300, 500, 800, 1000, 1300, 1600],
    "mode": [500, 800, 1100, 1500, 1900, 2400],
    "high": [800, 1200, 1600, 2200, 2600, 3300],
}
# berthing time mode [h]
ANCHOR_BERTHING_MODE = [0.40, 0.62, 0.82, 0.92, 1.02, 1.16]


def interpolated_triangular(seed, dwt, anchors):
    """Triangular distribution whose low/mode/high are interpolated on DWT."""
    return create_distribution(
        "triangular",
        seed=seed,
        low=float(np.interp(dwt, ANCHOR_DWT, anchors["low"])),
        mode=float(np.interp(dwt, ANCHOR_DWT, anchors["mode"])),
        high=float(np.interp(dwt, ANCHOR_DWT, anchors["high"])),
    )


def range_normal(seed, value_range):
    """Normal distribution with the range midpoint as mean; the range
    corresponds to +/- 3 standard deviations."""
    low, high = value_range
    return create_distribution(
        "normal",
        seed=seed,
        mean=(low + high) / 2,
        std=(high - low) / 6,
    )


def range_triangular(seed, low_mode_high):
    """Triangular distribution from (low, mode, high)."""
    low, mode, high = low_mode_high
    return create_distribution("triangular", seed=seed, low=low, mode=mode, high=high)


# ---------------------------------------------------------------------------
# Loading / discharging
# ---------------------------------------------------------------------------
# Whether a vessel arrives to LOAD cargo (loading=True) or to DISCHARGE cargo
# (loading=False) is drawn with the class specific probability p_loading
# (VESSEL_SPECS): small vessels mostly load, the large vessels (lr1, lr2)
# mostly / only discharge.

# Loading factor (fraction of the maximum draught range / cargo capacity).
# A vessel that is "empty" has a loading factor of around 0.1, a "full"
# vessel around 0.9 (both distributed, see the triangular parameters below).
LOADING_FACTOR_EMPTY = {"low": 0.02, "mode": 0.10, "high": 0.20}
LOADING_FACTOR_FULL = {"low": 0.80, "mode": 0.90, "high": 0.98}


def determine_loading(loading_draw, loading_probability):
    """True (vessel loads cargo) if the uniform draw falls below the class probability."""
    return bool(loading_draw < loading_probability)


def calculate_loading_factor_inbound(loading, loading_factor_empty, loading_factor_full):
    """Loading vessels arrive (nearly) empty, discharging vessels arrive full."""
    return loading_factor_empty if loading else loading_factor_full


def calculate_loading_factor_outbound(loading, loading_factor_empty, loading_factor_full):
    """Loading vessels leave full, discharging vessels leave (nearly) empty."""
    return loading_factor_full if loading else loading_factor_empty


def calculate_draught(
    loading_factor_inbound,
    T_loaded,
    T_unloaded,
):
    """Draught on arrival (inbound), never larger than MAX_DRAUGHT."""
    draught = (
        T_unloaded
        + loading_factor_inbound * (T_loaded - T_unloaded)
    )
    return np.minimum(draught, MAX_DRAUGHT)


def calculate_cargo_operation_time(
    L,
    B,
    T_loaded,
    CB,
    loading_factor_inbound,
    loading_factor_outbound,
    loading_rate,
    discharge_rate,
    loading=True
):
    """
    Time needed to transfer the cargo between the inbound and outbound
    loading factor. Uses the loading_rate if the vessel loads (loading=True)
    and the discharge_rate if it discharges (loading=False).
    """
    rate = loading_rate if loading else discharge_rate

    if rate <= 0:
        raise ValueError("Cargo transfer rate must be greater than zero.")

    cargo_volume = (
        CB * L * B * T_loaded
        * abs(loading_factor_outbound - loading_factor_inbound)
    )

    return cargo_volume / rate


# ---------------------------------------------------------------------------
# Berthing / deberthing time (hours)
# ---------------------------------------------------------------------------
# The mode of the berthing time is interpolated on DWT (larger vessels need
# tugs, slower approach speeds and more careful manoeuvring). Deberthing is
# generally quicker than berthing (no final approach / positioning), hence
# the 0.75 factor.
DEBERTHING_FACTOR = 0.75   # deberthing mode relative to berthing mode [-]
LOW_FACTOR = 0.65          # triangular low  = LOW_FACTOR  * mode
HIGH_FACTOR = 1.50         # triangular high = HIGH_FACTOR * mode (right-skewed)


def port_time_distribution(seed, dwt, factor=1.0):
    """Triangular distribution for (de)berthing time, scaled with DWT."""
    mode = factor * float(np.interp(dwt, ANCHOR_DWT, ANCHOR_BERTHING_MODE))
    return create_distribution(
        "triangular",
        seed=seed,
        low=LOW_FACTOR * mode,
        mode=mode,
        high=HIGH_FACTOR * mode,
    )


def draught_distribution(seed, vessel_class, loaded=True):
    """Triangular draught distribution for the given vessel class.
    The low / mode / high are capped at MAX_DRAUGHT, so a sampled draught can
    never exceed the limit (this truncates the upper range of the lr2)."""
    key = "T_loaded" if loaded else "T_unloaded"
    low, mode, high = (
        min(value, MAX_DRAUGHT) for value in VESSEL_SPECS[vessel_class][key]
    )
    return create_distribution(
        "triangular",
        seed=seed,
        low=low,
        mode=mode,
        high=high,
    )


# Correlation between the length and the draught per class (from the figure)
LENGTH_DRAUGHT_CORRELATION = {
    "coastal": 0.65,
    "gp": 0.30,
    "handysize": 0.30,
    "mr": 0.05,
    "lr1": 0.30,
    "lr2": 0.40,
    "suezmax": 0.40,
}


def build_correlation(r_LT):
    """8x8 correlation matrix; r_LT is the L - T_loaded correlation."""
    return np.array([
        [1.00,       0.75,       0.93 * r_LT, r_LT,       0.00, 0.00, 0.45, 0.40],
        [0.75,       1.00,       0.86 * r_LT, 0.93 * r_LT, 0.00, 0.00, 0.40, 0.35],
        [0.93 * r_LT, 0.86 * r_LT, 1.00,       0.75,       0.00, 0.00, 0.15, 0.10],
        [r_LT,       0.93 * r_LT, 0.75,       1.00,       0.00, 0.00, 0.20, 0.15],
        [0.00,       0.00,       0.00,       0.00,       1.00, 0.00, 0.15, 0.10],
        [0.00,       0.00,       0.00,       0.00,       0.00, 1.00, 0.15, 0.10],
        [0.45,       0.40,       0.15,       0.20,       0.15, 0.15, 1.00, 0.60],
        [0.40,       0.35,       0.10,       0.15,       0.10, 0.10, 0.60, 1.00],
    ])


# The fleet composition
def create_fleet_data(
    student_number,
    Vessel,
    port,
    terminal_name_of_call,
):
    """
    Create the fleet composition, fleet data and correlation matrices
    for the product tanker fleet (coastal ... suezmax).

    All random seeds are generated with generate_seed(student_number,
    vessel_class, variable).

    Parameters
    ----------
    student_number : int or str
        Master seed from which all distribution seeds are generated.
    Vessel : class
        Vessel class used for every vessel in the fleet.
    port : object
        Port object; the terminal is looked up in port.terminals.
    terminal_name_of_call : str
        Key of the terminal the vessels will call at.
    """
    master_seed = student_number

    def make_seed(vessel_class, variable):
        return generate_seed(master_seed, vessel_class, variable)

    terminal = port.terminals[terminal_name_of_call]

    # Fleet shares from the AIS voyages (481 voyages, 255 vessels). Ordering the
    # AIS classes by length lines them up with the draught-length figure:
    #   coasters   52.8 % : L < ~145 m              -> coastal + gp (split 65 / 35)
    #   Handysize  23.1 % : ~145-173 m  } together  -> handysize
    #   Handymax    9.1 % : ~173-181 m  }
    #   Panamax    12.5 % : the stack at ~183 m     -> mr
    #   Aframax + Suezmax (2.3 % + 0.2 %) : 244-278 m -> lr2 (244-248 m) and
    #   suezmax (274-278 m); the 2.5 % is split 1 : 2 as in the figure (2 vs 4
    #   vessels), the figure also shows more vessels at 274-278 than at 244-248.
    # There are no vessels between ~190 and ~240 m, hence no lr1 (share 0).
    fleet_composition = pd.DataFrame([
        {"vessel_class": "coastal", "fleet_probability": 0.343},
        {"vessel_class": "gp", "fleet_probability": 0.185},
        {"vessel_class": "handysize", "fleet_probability": 0.322},
        {"vessel_class": "mr", "fleet_probability": 0.125},
        {"vessel_class": "lr1", "fleet_probability": 0.0},
        {"vessel_class": "lr2", "fleet_probability": 0.008},
        {"vessel_class": "suezmax", "fleet_probability": 0.017},
    ])

    fleet_composition["fleet_probability"] /= (
        fleet_composition["fleet_probability"].sum()
    )

    # The fleet data
    # NB: the order of the keys matters for the functions that depend on other
    # properties (loading -> loading_factor_inbound/outbound -> T, loading_time).
    fleet_data = pd.DataFrame([
        {
            "vessel_class": "coastal",
            "vessel_object": Vessel,
            "L": range_triangular(make_seed("coastal", "L"), VESSEL_SPECS["coastal"]["L"]),
            "B": range_normal(make_seed("coastal", "B"), VESSEL_SPECS["coastal"]["B"]),
            "T_unloaded": draught_distribution(make_seed("coastal", "T_unloaded"), "coastal", loaded=False),
            "T_loaded": draught_distribution(make_seed("coastal", "T_loaded"), "coastal", loaded=True),
            "CB": interpolated_triangular(make_seed("coastal", "CB"), VESSEL_SPECS["coastal"]["dwt"], ANCHOR_CB),
            "loading_rate": interpolated_triangular(make_seed("coastal", "loading_rate"), VESSEL_SPECS["coastal"]["dwt"], ANCHOR_CARGO_RATE),
            "discharge_rate": interpolated_triangular(make_seed("coastal", "discharge_rate"), VESSEL_SPECS["coastal"]["dwt"], ANCHOR_CARGO_RATE),
            "loading_factor_empty": create_distribution("triangular", seed=make_seed("coastal", "loading_factor_empty"), **LOADING_FACTOR_EMPTY),
            "loading_factor_full": create_distribution("triangular", seed=make_seed("coastal", "loading_factor_full"), **LOADING_FACTOR_FULL),
            "loading_draw": create_distribution("uniform", seed=make_seed("coastal", "loading"), low=0.0, high=1.0),
            "loading_probability": VESSEL_SPECS["coastal"]["p_loading"],
            "loading": determine_loading,
            "loading_factor_inbound": calculate_loading_factor_inbound,
            "loading_factor_outbound": calculate_loading_factor_outbound,
            "T": calculate_draught,
            "berthing_time": port_time_distribution(make_seed("coastal", "berthing_time"), VESSEL_SPECS["coastal"]["dwt"]),
            "deberthing_time": port_time_distribution(make_seed("coastal", "deberthing_time"), VESSEL_SPECS["coastal"]["dwt"], factor=DEBERTHING_FACTOR),
            "loading_time": calculate_cargo_operation_time,
            "terminal": terminal,
            "bound": "inbound",
            "v": 4.5,
            "type": "Cargo",
            "next_destination": "8866318",
            "name": "coastal",
        },
        {
            "vessel_class": "gp",
            "vessel_object": Vessel,
            "L": range_triangular(make_seed("gp", "L"), VESSEL_SPECS["gp"]["L"]),
            "B": range_normal(make_seed("gp", "B"), VESSEL_SPECS["gp"]["B"]),
            "T_unloaded": draught_distribution(make_seed("gp", "T_unloaded"), "gp", loaded=False),
            "T_loaded": draught_distribution(make_seed("gp", "T_loaded"), "gp", loaded=True),
            "CB": interpolated_triangular(make_seed("gp", "CB"), VESSEL_SPECS["gp"]["dwt"], ANCHOR_CB),
            "loading_rate": interpolated_triangular(make_seed("gp", "loading_rate"), VESSEL_SPECS["gp"]["dwt"], ANCHOR_CARGO_RATE),
            "discharge_rate": interpolated_triangular(make_seed("gp", "discharge_rate"), VESSEL_SPECS["gp"]["dwt"], ANCHOR_CARGO_RATE),
            "loading_factor_empty": create_distribution("triangular", seed=make_seed("gp", "loading_factor_empty"), **LOADING_FACTOR_EMPTY),
            "loading_factor_full": create_distribution("triangular", seed=make_seed("gp", "loading_factor_full"), **LOADING_FACTOR_FULL),
            "loading_draw": create_distribution("uniform", seed=make_seed("gp", "loading"), low=0.0, high=1.0),
            "loading_probability": VESSEL_SPECS["gp"]["p_loading"],
            "loading": determine_loading,
            "loading_factor_inbound": calculate_loading_factor_inbound,
            "loading_factor_outbound": calculate_loading_factor_outbound,
            "T": calculate_draught,
            "berthing_time": port_time_distribution(make_seed("gp", "berthing_time"), VESSEL_SPECS["gp"]["dwt"]),
            "deberthing_time": port_time_distribution(make_seed("gp", "deberthing_time"), VESSEL_SPECS["gp"]["dwt"], factor=DEBERTHING_FACTOR),
            "loading_time": calculate_cargo_operation_time,
            "terminal": terminal,
            "bound": "inbound",
            "v": 4.5,
            "type": "Cargo",
            "next_destination": "8866318",
            "name": "gp",
        },
        {
            "vessel_class": "handysize",
            "vessel_object": Vessel,
            "L": range_triangular(make_seed("handysize", "L"), VESSEL_SPECS["handysize"]["L"]),
            "B": range_normal(make_seed("handysize", "B"), VESSEL_SPECS["handysize"]["B"]),
            "T_unloaded": draught_distribution(make_seed("handysize", "T_unloaded"), "handysize", loaded=False),
            "T_loaded": draught_distribution(make_seed("handysize", "T_loaded"), "handysize", loaded=True),
            "CB": interpolated_triangular(make_seed("handysize", "CB"), VESSEL_SPECS["handysize"]["dwt"], ANCHOR_CB),
            "loading_rate": interpolated_triangular(make_seed("handysize", "loading_rate"), VESSEL_SPECS["handysize"]["dwt"], ANCHOR_CARGO_RATE),
            "discharge_rate": interpolated_triangular(make_seed("handysize", "discharge_rate"), VESSEL_SPECS["handysize"]["dwt"], ANCHOR_CARGO_RATE),
            "loading_factor_empty": create_distribution("triangular", seed=make_seed("handysize", "loading_factor_empty"), **LOADING_FACTOR_EMPTY),
            "loading_factor_full": create_distribution("triangular", seed=make_seed("handysize", "loading_factor_full"), **LOADING_FACTOR_FULL),
            "loading_draw": create_distribution("uniform", seed=make_seed("handysize", "loading"), low=0.0, high=1.0),
            "loading_probability": VESSEL_SPECS["handysize"]["p_loading"],
            "loading": determine_loading,
            "loading_factor_inbound": calculate_loading_factor_inbound,
            "loading_factor_outbound": calculate_loading_factor_outbound,
            "T": calculate_draught,
            "berthing_time": port_time_distribution(make_seed("handysize", "berthing_time"), VESSEL_SPECS["handysize"]["dwt"]),
            "deberthing_time": port_time_distribution(make_seed("handysize", "deberthing_time"), VESSEL_SPECS["handysize"]["dwt"], factor=DEBERTHING_FACTOR),
            "loading_time": calculate_cargo_operation_time,
            "terminal": terminal,
            "bound": "inbound",
            "v": 4.5,
            "type": "Cargo",
            "next_destination": "8866318",
            "name": "handysize",
        },
        {
            "vessel_class": "mr",
            "vessel_object": Vessel,
            "L": range_triangular(make_seed("mr", "L"), VESSEL_SPECS["mr"]["L"]),
            "B": range_normal(make_seed("mr", "B"), VESSEL_SPECS["mr"]["B"]),
            "T_unloaded": draught_distribution(make_seed("mr", "T_unloaded"), "mr", loaded=False),
            "T_loaded": draught_distribution(make_seed("mr", "T_loaded"), "mr", loaded=True),
            "CB": interpolated_triangular(make_seed("mr", "CB"), VESSEL_SPECS["mr"]["dwt"], ANCHOR_CB),
            "loading_rate": interpolated_triangular(make_seed("mr", "loading_rate"), VESSEL_SPECS["mr"]["dwt"], ANCHOR_CARGO_RATE),
            "discharge_rate": interpolated_triangular(make_seed("mr", "discharge_rate"), VESSEL_SPECS["mr"]["dwt"], ANCHOR_CARGO_RATE),
            "loading_factor_empty": create_distribution("triangular", seed=make_seed("mr", "loading_factor_empty"), **LOADING_FACTOR_EMPTY),
            "loading_factor_full": create_distribution("triangular", seed=make_seed("mr", "loading_factor_full"), **LOADING_FACTOR_FULL),
            "loading_draw": create_distribution("uniform", seed=make_seed("mr", "loading"), low=0.0, high=1.0),
            "loading_probability": VESSEL_SPECS["mr"]["p_loading"],
            "loading": determine_loading,
            "loading_factor_inbound": calculate_loading_factor_inbound,
            "loading_factor_outbound": calculate_loading_factor_outbound,
            "T": calculate_draught,
            "berthing_time": port_time_distribution(make_seed("mr", "berthing_time"), VESSEL_SPECS["mr"]["dwt"]),
            "deberthing_time": port_time_distribution(make_seed("mr", "deberthing_time"), VESSEL_SPECS["mr"]["dwt"], factor=DEBERTHING_FACTOR),
            "loading_time": calculate_cargo_operation_time,
            "terminal": terminal,
            "bound": "inbound",
            "v": 4.5,
            "type": "Cargo",
            "next_destination": "8866318",
            "name": "mr",
        },
        {
            "vessel_class": "lr1",
            "vessel_object": Vessel,
            "L": range_triangular(make_seed("lr1", "L"), VESSEL_SPECS["lr1"]["L"]),
            "B": range_normal(make_seed("lr1", "B"), VESSEL_SPECS["lr1"]["B"]),
            "T_unloaded": draught_distribution(make_seed("lr1", "T_unloaded"), "lr1", loaded=False),
            "T_loaded": draught_distribution(make_seed("lr1", "T_loaded"), "lr1", loaded=True),
            "CB": interpolated_triangular(make_seed("lr1", "CB"), VESSEL_SPECS["lr1"]["dwt"], ANCHOR_CB),
            "loading_rate": interpolated_triangular(make_seed("lr1", "loading_rate"), VESSEL_SPECS["lr1"]["dwt"], ANCHOR_CARGO_RATE),
            "discharge_rate": interpolated_triangular(make_seed("lr1", "discharge_rate"), VESSEL_SPECS["lr1"]["dwt"], ANCHOR_CARGO_RATE),
            "loading_factor_empty": create_distribution("triangular", seed=make_seed("lr1", "loading_factor_empty"), **LOADING_FACTOR_EMPTY),
            "loading_factor_full": create_distribution("triangular", seed=make_seed("lr1", "loading_factor_full"), **LOADING_FACTOR_FULL),
            "loading_draw": create_distribution("uniform", seed=make_seed("lr1", "loading"), low=0.0, high=1.0),
            "loading_probability": VESSEL_SPECS["lr1"]["p_loading"],
            "loading": determine_loading,
            "loading_factor_inbound": calculate_loading_factor_inbound,
            "loading_factor_outbound": calculate_loading_factor_outbound,
            "T": calculate_draught,
            "berthing_time": port_time_distribution(make_seed("lr1", "berthing_time"), VESSEL_SPECS["lr1"]["dwt"]),
            "deberthing_time": port_time_distribution(make_seed("lr1", "deberthing_time"), VESSEL_SPECS["lr1"]["dwt"], factor=DEBERTHING_FACTOR),
            "loading_time": calculate_cargo_operation_time,
            "terminal": terminal,
            "bound": "inbound",
            "v": 4.5,
            "type": "Cargo",
            "next_destination": "8866318",
            "name": "lr1",
        },
        {
            "vessel_class": "lr2",
            "vessel_object": Vessel,
            "L": range_triangular(make_seed("lr2", "L"), VESSEL_SPECS["lr2"]["L"]),
            "B": range_normal(make_seed("lr2", "B"), VESSEL_SPECS["lr2"]["B"]),
            "T_unloaded": draught_distribution(make_seed("lr2", "T_unloaded"), "lr2", loaded=False),
            "T_loaded": draught_distribution(make_seed("lr2", "T_loaded"), "lr2", loaded=True),
            "CB": interpolated_triangular(make_seed("lr2", "CB"), VESSEL_SPECS["lr2"]["dwt"], ANCHOR_CB),
            "loading_rate": interpolated_triangular(make_seed("lr2", "loading_rate"), VESSEL_SPECS["lr2"]["dwt"], ANCHOR_CARGO_RATE),
            "discharge_rate": interpolated_triangular(make_seed("lr2", "discharge_rate"), VESSEL_SPECS["lr2"]["dwt"], ANCHOR_CARGO_RATE),
            "loading_factor_empty": create_distribution("triangular", seed=make_seed("lr2", "loading_factor_empty"), **LOADING_FACTOR_EMPTY),
            "loading_factor_full": create_distribution("triangular", seed=make_seed("lr2", "loading_factor_full"), **LOADING_FACTOR_FULL),
            "loading_draw": create_distribution("uniform", seed=make_seed("lr2", "loading"), low=0.0, high=1.0),
            "loading_probability": VESSEL_SPECS["lr2"]["p_loading"],
            "loading": determine_loading,
            "loading_factor_inbound": calculate_loading_factor_inbound,
            "loading_factor_outbound": calculate_loading_factor_outbound,
            "T": calculate_draught,
            "berthing_time": port_time_distribution(make_seed("lr2", "berthing_time"), VESSEL_SPECS["lr2"]["dwt"]),
            "deberthing_time": port_time_distribution(make_seed("lr2", "deberthing_time"), VESSEL_SPECS["lr2"]["dwt"], factor=DEBERTHING_FACTOR),
            "loading_time": calculate_cargo_operation_time,
            "terminal": terminal,
            "bound": "inbound",
            "v": 4.5,
            "type": "Cargo",
            "next_destination": "8866318",
            "name": "lr2",
        },
        {
            "vessel_class": "suezmax",
            "vessel_object": Vessel,
            "L": range_triangular(make_seed("suezmax", "L"), VESSEL_SPECS["suezmax"]["L"]),
            "B": range_normal(make_seed("suezmax", "B"), VESSEL_SPECS["suezmax"]["B"]),
            "T_unloaded": draught_distribution(make_seed("suezmax", "T_unloaded"), "suezmax", loaded=False),
            "T_loaded": draught_distribution(make_seed("suezmax", "T_loaded"), "suezmax", loaded=True),
            "CB": interpolated_triangular(make_seed("suezmax", "CB"), VESSEL_SPECS["suezmax"]["dwt"], ANCHOR_CB),
            "loading_rate": interpolated_triangular(make_seed("suezmax", "loading_rate"), VESSEL_SPECS["suezmax"]["dwt"], ANCHOR_CARGO_RATE),
            "discharge_rate": interpolated_triangular(make_seed("suezmax", "discharge_rate"), VESSEL_SPECS["suezmax"]["dwt"], ANCHOR_CARGO_RATE),
            "loading_factor_empty": create_distribution("triangular", seed=make_seed("suezmax", "loading_factor_empty"), **LOADING_FACTOR_EMPTY),
            "loading_factor_full": create_distribution("triangular", seed=make_seed("suezmax", "loading_factor_full"), **LOADING_FACTOR_FULL),
            "loading_draw": create_distribution("uniform", seed=make_seed("suezmax", "loading"), low=0.0, high=1.0),
            "loading_probability": VESSEL_SPECS["suezmax"]["p_loading"],
            "loading": determine_loading,
            "loading_factor_inbound": calculate_loading_factor_inbound,
            "loading_factor_outbound": calculate_loading_factor_outbound,
            "T": calculate_draught,
            "berthing_time": port_time_distribution(make_seed("suezmax", "berthing_time"), VESSEL_SPECS["suezmax"]["dwt"]),
            "deberthing_time": port_time_distribution(make_seed("suezmax", "deberthing_time"), VESSEL_SPECS["suezmax"]["dwt"], factor=DEBERTHING_FACTOR),
            "loading_time": calculate_cargo_operation_time,
            "terminal": terminal,
            "bound": "inbound",
            "v": 4.5,
            "type": "Cargo",
            "next_destination": "8866318",
            "name": "suezmax",
        },
    ])

    # correlation matrices
    variables = [
        "L",
        "B",
        "T_unloaded",
        "T_loaded",
        "loading_factor_empty",
        "loading_factor_full",
        "berthing_time",
        "deberthing_time",
    ]

    # Within a class, longer / wider vessels take somewhat longer to (de)berth.
    # Berthing and deberthing are strongly linked (same tugs, crew, conditions).
    # The length-draught correlation differs per class (strong for the coastal
    # vessels, ~0 for the mr stack at a single length, see the figure).
    correlation_matrices = {
        vessel_class: pd.DataFrame(
            build_correlation(LENGTH_DRAUGHT_CORRELATION[vessel_class]),
            index=variables,
            columns=variables,
        )
        for vessel_class in fleet_composition["vessel_class"]
    }

    return fleet_composition, fleet_data, correlation_matrices