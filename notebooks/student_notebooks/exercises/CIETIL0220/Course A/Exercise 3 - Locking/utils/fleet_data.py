import pandas as pd
from opentnsim.core.utils import create_object, create_distribution
from opentnsim.lock import LockComplexTraversable
from utils.assignment_functions import generate_seed, calculate_draught
import hashlib

# The fleet composition
def create_fleet_data(student_number, Vessel):
    fleet_composition = pd.DataFrame([
        {"vessel_class": "BII-4", "fleet_probability": 0.138462},
        {"vessel_class": "BII-6l", "fleet_probability": 0.061539},
        {"vessel_class": "C3b", "fleet_probability": 0.005},
        {"vessel_class": "C3l", "fleet_probability": 0.061538},
        {"vessel_class": "C4", "fleet_probability": 0.184615},
        {"vessel_class": "M5", "fleet_probability": 0.005},
        {"vessel_class": "M6", "fleet_probability": 0.015385},
        {"vessel_class": "M7", "fleet_probability": 0.005},
        {"vessel_class": "M8", "fleet_probability": 0.169231},
        {"vessel_class": "M9", "fleet_probability": 0.107692},
        {"vessel_class": "M10", "fleet_probability": 0.015385},
        {"vessel_class": "M11", "fleet_probability": 0.138462},
        {"vessel_class": "M12", "fleet_probability": 0.107692},
    ])

    fleet_composition["fleet_probability"] /= (
        fleet_composition["fleet_probability"].sum()
    )

    # The fleet data
    fleet_data = pd.DataFrame([
        # Motorized vessels
        {
            "vessel_class": "M5",
            "vessel_object": Vessel,
            "L": create_distribution(
                'normal', 
                seed=generate_seed(student_number,'M5','L'), 
                **{'mean': 79.97, 'std': 3.13
            }),
            "B": create_distribution(
                'normal', 
                seed=generate_seed(student_number,'M5','B'), 
                **{'mean': 8.20, 'std': 0.023
            }),
            "T_loaded": create_distribution(
                'normal', 
                seed=generate_seed(student_number,'M5','T_loaded'), 
                **{'mean': 2.70, 'std': 0.12
            }),
            "T_unloaded": create_distribution(
                'normal', 
                seed=generate_seed(student_number,'M5','T_unloaded'), 
                **{'mean': 1.50, 'std': 0.12
            }),
            "T": calculate_draught,
            "v": 3.,
            "type": 'Inland - Motor vessel',
            "name": "M5",
        },
        {
            "vessel_class": "M6",
            "vessel_object": Vessel,
            "L": create_distribution('normal', seed=generate_seed(student_number, 'M6', 'L'), **{
                'mean': 80.07, 'std': 4.88
            }),
            "B": create_distribution('triangular', seed=generate_seed(student_number, 'M6', 'B'), **{
                'low': 8.94, 'mode': 9.42, 'high': 9.50
            }),
            "T_loaded": create_distribution('normal', seed=generate_seed(student_number, 'M6', 'T_loaded'), **{
                'mean': 2.90, 'std': 0.12
            }),
            "T_unloaded": create_distribution('normal', seed=generate_seed(student_number, 'M6', 'T_unloaded'), **{
                'mean': 1.00, 'std': 0.12
            }),
            "T": calculate_draught,
            "v": create_distribution('constant', **{'value': 3}),
            "type": 'Inland - Motor vessel',
            "name": "M6",
        },
        {
            "vessel_class": "M7",
            "vessel_object": Vessel,
            "L": create_distribution('normal', seed=generate_seed(student_number, 'M7', 'L'), **{
                'mean': 100.18, 'std': 7.71
            }),
            "B": create_distribution('triangular', seed=generate_seed(student_number, 'M7', 'B'), **{
                'low': 9.00, 'mode': 9.50, 'high': 9.53
            }),
            "T_loaded": create_distribution('normal', seed=generate_seed(student_number, 'M7', 'T_loaded'), **{
                'mean': 3.00, 'std': 0.12
            }),
            "T_unloaded": create_distribution('normal', seed=generate_seed(student_number, 'M7', 'T_unloaded'), **{
                'mean': 1.00, 'std': 0.12
            }),
            "T": calculate_draught,
            "v": create_distribution('constant', **{'value': 3}),
            "type": 'Inland - Motor vessel',
            "name": "M7",
        },
        {
            "vessel_class": "M8",
            "vessel_object": Vessel,
            "L": create_distribution('triangular', seed=generate_seed(student_number, 'M8', 'L'), **{
                'low': 85.60, 'mode': 105.68, 'high': 109.99
            }),
            "B": create_distribution('triangular', seed=generate_seed(student_number, 'M8', 'B'), **{
                'low': 10.20, 'mode': 11.39, 'high': 11.45
            }),
            "T_loaded": create_distribution('normal', seed=generate_seed(student_number, 'M8', 'T_loaded'), **{
                'mean': 3.50, 'std': 0.15
            }),
            "T_unloaded": create_distribution('normal', seed=generate_seed(student_number, 'M8', 'T_unloaded'), **{
                'mean': 1.80, 'std': 0.15
            }),
            "T": calculate_draught,
            "v": create_distribution('constant', **{'value': 3}),
            "type": 'Inland - Motor vessel',
            "name": "M8",
        },
        {
            "vessel_class": "M9",
            "vessel_object": Vessel,
            "L": create_distribution('normal', seed=generate_seed(student_number, 'M9', 'L'), **{
                'mean': 135, 'std': 9.5
            }),
            "B": create_distribution('normal', seed=generate_seed(student_number, 'M9', 'B'), **{
                'mean': 11.4, 'std': 0.49
            }),
            "T_loaded": create_distribution('normal', seed=generate_seed(student_number, 'M9', 'T_loaded'), **{
                'mean': 3.5, 'std': 0.15
            }),
            "T_unloaded": create_distribution('normal', seed=generate_seed(student_number, 'M9', 'T_unloaded'), **{
                'mean': 1.8, 'std': 0.15
            }),
            "T": calculate_draught,
            "v": create_distribution('constant', **{'value': 3}),
            "type": 'Inland - Motor vessel',
            "name": "M9",
        },
        {
            "vessel_class": "M10",
            "vessel_object": Vessel,
            "L": create_distribution('triangular', seed=generate_seed(student_number, 'M10', 'L'), **{
                'low': 85.6, 'mode': 110, 'high': 111
            }),
            "B": create_distribution('triangular', seed=generate_seed(student_number, 'M10', 'B'), **{
                'low': 11.51, 'mode': 13.5, 'high': 14.30
            }),
            "T_loaded": create_distribution('normal', seed=generate_seed(student_number, 'M10', 'T_loaded'), **{
                'mean': 4.0, 'std': 0.15
            }),
            "T_unloaded": create_distribution('normal', seed=generate_seed(student_number, 'M10', 'T_unloaded'), **{
                'mean': 2.0, 'std': 0.15
            }),
            "T": calculate_draught,
            "v": create_distribution('constant', **{'value': 3}),
            "type": 'Inland - Motor vessel',
            "name": "M10",
        },
        {
            "vessel_class": "M11",
            "vessel_object": Vessel,
            "L": create_distribution('normal', seed=generate_seed(student_number, 'M11', 'L'), **{
                'mean': 135, 'std': 9.5
            }),
            "B": create_distribution('triangular', seed=generate_seed(student_number, 'M11', 'B'), **{
                'low': 11.51, 'mode': 14.2, 'high': 14.30
            }),
            "T_loaded": create_distribution('normal', seed=generate_seed(student_number, 'M11', 'T_loaded'), **{
                'mean': 4.0, 'std': 0.15
            }),
            "T_unloaded": create_distribution('normal', seed=generate_seed(student_number, 'M11', 'T_unloaded'), **{
                'mean': 2.0, 'std': 0.15
            }),
            "T": calculate_draught,
            "v": create_distribution('constant', **{'value': 3}),
            "type": 'Inland - Motor vessel',
            "name": "M11",
        },
        {
            "vessel_class": "M12",
            "vessel_object": Vessel,
            "L": create_distribution('normal', seed=generate_seed(student_number, 'M12', 'L'), **{
                'mean': 135, 'std': 9.5
            }),
            "B": create_distribution('normal', seed=generate_seed(student_number, 'M12', 'B'), **{
                'mean': 17.0, 'std': 0.73
            }),
            "T_loaded": create_distribution('normal', seed=generate_seed(student_number, 'M12', 'T_loaded'), **{
                'mean': 4.0, 'std': 0.15
            }),
            "T_unloaded": create_distribution('normal', seed=generate_seed(student_number, 'M12', 'T_unloaded'), **{
                'mean': 2.0, 'std': 0.15
            }),
            "T": calculate_draught,
            "v": create_distribution('constant', **{'value': 3}),
            "type": 'Inland - Motor vessel',
            "name": "M12",
        },

        # Push-tow units
        {
            "vessel_class": "BII-4",
            "vessel_object": Vessel,
            "L": create_distribution('normal', seed=generate_seed(student_number, 'BII-4', 'L'), **{
                'mean': 189, 'std': 3.12
            }),
            "B": create_distribution('constant', **{
                'value': 22.80
            }),
            "T_loaded": create_distribution('triangular', seed=generate_seed(student_number, 'BII-4', 'T_loaded'), **{
                'low': 3.73, 'mode': 3.98, 'high': 4.10
            }),
            "T_unloaded": create_distribution('normal', seed=generate_seed(student_number, 'BII-4', 'T_unloaded'), **{
                'mean': 2.0, 'std': 0.37
            }),
            "T": calculate_draught,
            "v": create_distribution('constant', **{'value': 3}),
            "type": 'Inland - Push barge convoy',
            "name": "BII-4",
        },
        {
            "vessel_class": "BII-6l",
            "vessel_object": Vessel,
            "L": create_distribution('triangular', seed=generate_seed(student_number, 'BII-6l', 'L'), **{
                'low': 231, 'mode': 268, 'high': 275
            }),
            "B": create_distribution('normal', seed=generate_seed(student_number, 'BII-6l', 'B'), **{
                'mean': 22.80, 'std': 0.008
            }),
            "T_loaded": create_distribution('triangular', seed=generate_seed(student_number, 'BII-6l', 'T_loaded'), **{
                'low': 2.82, 'mode': 4.10, 'high': 4.46
            }),
            "T_unloaded": create_distribution('normal', seed=generate_seed(student_number, 'BII-6l', 'T_unloaded'), **{
                'mean': 2.0, 'std': 0.37
            }),
            "T": calculate_draught,
            "v": create_distribution('constant', **{'value': 3}),
            "type": 'Inland - Push barge convoy',
            "name": "BII-6l",
        },

        # Coupled units
        {
            "vessel_class": "C3l",
            "vessel_object": Vessel,
            "L": create_distribution('normal', seed=generate_seed(student_number, 'C3l', 'L'), **{
                'mean': 180, 'std': 6.24
            }),
            "B": create_distribution('normal', seed=generate_seed(student_number, 'C3l', 'B'), **{
                'mean': 11.40, 'std': 0.175
            }),
            "T_loaded": create_distribution('normal', seed=generate_seed(student_number, 'C3l', 'T_loaded'), **{
                'mean': 3.50, 'std': 0.15
            }),
            "T_unloaded": create_distribution('normal', seed=generate_seed(student_number, 'C3l', 'T_unloaded'), **{
                'mean': 1.80, 'std': 0.15
            }),
            "T": calculate_draught,
            "v": create_distribution('constant', **{'value': 3}),
            "type": 'Inland - Coupled vessel convoy',
            "name": "C3l",
        },
        {
            "vessel_class": "C3b",
            "vessel_object": Vessel,
            "L": create_distribution('triangular', seed=generate_seed(student_number, 'C3b', 'L'), **{
                'low': 95, 'mode': 108, 'high': 110
            }),
            "B": create_distribution('triangular', seed=generate_seed(student_number, 'C3b', 'B'), **{
                'low': 20.90, 'mode': 22.80, 'high': 23.40
            }),
            "T_loaded": create_distribution('normal', seed=generate_seed(student_number, 'C3b', 'T_loaded'), **{
                'mean': 3.50, 'std': 0.15
            }),
            "T_unloaded": create_distribution('normal', seed=generate_seed(student_number, 'C3b', 'T_unloaded'), **{
                'mean': 1.80, 'std': 0.15
            }),
            "T": calculate_draught,
            "v": create_distribution('constant', **{'value': 3}),
            "type": 'Inland - Coupled vessel convoy',
            "name": "C3b",
        },
        {
            "vessel_class": "C4",
            "vessel_object": Vessel,
            "L": create_distribution('normal', seed=generate_seed(student_number, 'C4', 'L'), **{
                'mean': 184, 'std': 5.85
            }),
            "B": create_distribution('triangular', seed=generate_seed(student_number, 'C4', 'B'), **{
                'low': 21.00, 'mode': 22.80, 'high': 22.80
            }),
            "T_loaded": create_distribution('normal', seed=generate_seed(student_number, 'C4', 'T_loaded'), **{
                'mean': 3.50, 'std': 0.15
            }),
            "T_unloaded": create_distribution('normal', seed=generate_seed(student_number, 'C4', 'T_unloaded'), **{
                'mean': 1.80, 'std': 0.15
            }),
            "T": calculate_draught,
            "v": create_distribution('constant', **{'value': 3}),
            "type": 'Inland - Coupled vessel convoy',
            "name": "C4",
        },
    ])

    # correlation matrices
    correlation_matrices = {

        # Motorized cargo vessels
        "M5": pd.DataFrame(
            [
                [1.0, 0.70, 0.35, 0.50],
                [0.70, 1.0, 0.35, 0.55],
                [0.35, 0.35, 1.0, 0.75],
                [0.50, 0.55, 0.75, 1.0],
            ],
            index=["L", "B", "T_unloaded", "T_loaded"],
            columns=["L", "B", "T_unloaded", "T_loaded"],
        ),

        "M6": pd.DataFrame(
            [
                [1.0, 0.70, 0.35, 0.50],
                [0.70, 1.0, 0.35, 0.55],
                [0.35, 0.35, 1.0, 0.75],
                [0.50, 0.55, 0.75, 1.0],
            ],
            index=["L", "B", "T_unloaded", "T_loaded"],
            columns=["L", "B", "T_unloaded", "T_loaded"],
        ),

        "M7": pd.DataFrame(
            [
                [1.0, 0.70, 0.35, 0.50],
                [0.70, 1.0, 0.35, 0.55],
                [0.35, 0.35, 1.0, 0.75],
                [0.50, 0.55, 0.75, 1.0],
            ],
            index=["L", "B", "T_unloaded", "T_loaded"],
            columns=["L", "B", "T_unloaded", "T_loaded"],
        ),

        "M8": pd.DataFrame(
            [
                [1.0, 0.70, 0.35, 0.50],
                [0.70, 1.0, 0.35, 0.55],
                [0.35, 0.35, 1.0, 0.75],
                [0.50, 0.55, 0.75, 1.0],
            ],
            index=["L", "B", "T_unloaded", "T_loaded"],
            columns=["L", "B", "T_unloaded", "T_loaded"],
        ),

        "M9": pd.DataFrame(
            [
                [1.0, 0.70, 0.35, 0.50],
                [0.70, 1.0, 0.35, 0.55],
                [0.35, 0.35, 1.0, 0.75],
                [0.50, 0.55, 0.75, 1.0],
            ],
            index=["L", "B", "T_unloaded", "T_loaded"],
            columns=["L", "B", "T_unloaded", "T_loaded"],
        ),

        "M10": pd.DataFrame(
            [
                [1.0, 0.70, 0.35, 0.50],
                [0.70, 1.0, 0.35, 0.55],
                [0.35, 0.35, 1.0, 0.75],
                [0.50, 0.55, 0.75, 1.0],
            ],
            index=["L", "B", "T_unloaded", "T_loaded"],
            columns=["L", "B", "T_unloaded", "T_loaded"],
        ),

        "M11": pd.DataFrame(
            [
                [1.0, 0.70, 0.35, 0.50],
                [0.70, 1.0, 0.35, 0.55],
                [0.35, 0.35, 1.0, 0.75],
                [0.50, 0.55, 0.75, 1.0],
            ],
            index=["L", "B", "T_unloaded", "T_loaded"],
            columns=["L", "B", "T_unloaded", "T_loaded"],
        ),

        "M12": pd.DataFrame(
            [
                [1.0, 0.70, 0.35, 0.50],
                [0.70, 1.0, 0.35, 0.55],
                [0.35, 0.35, 1.0, 0.75],
                [0.50, 0.55, 0.75, 1.0],
            ],
            index=["L", "B", "T_unloaded", "T_loaded"],
            columns=["L", "B", "T_unloaded", "T_loaded"],
        ),

        # Push-tow units
        "BII-4": pd.DataFrame(
            [
                [1.0, 0.65, 0.25, 0.40],
                [0.65, 1.0, 0.30, 0.50],
                [0.25, 0.30, 1.0, 0.70],
                [0.40, 0.50, 0.70, 1.0],
            ],
            index=["L", "B", "T_unloaded", "T_loaded"],
            columns=["L", "B", "T_unloaded", "T_loaded"],
        ),
        "BII-6l": pd.DataFrame(
            [
                [1.0, 0.65, 0.25, 0.40],
                [0.65, 1.0, 0.30, 0.50],
                [0.25, 0.30, 1.0, 0.70],
                [0.40, 0.50, 0.70, 1.0],
            ],
            index=["L", "B", "T_unloaded", "T_loaded"],
            columns=["L", "B", "T_unloaded", "T_loaded"],
        ),

        # Coupled units
        "C3l": pd.DataFrame(
            [
                [1.0, 0.75, 0.30, 0.45],
                [0.75, 1.0, 0.35, 0.60],
                [0.30, 0.35, 1.0, 0.75],
                [0.45, 0.60, 0.75, 1.0],
            ],
            index=["L", "B", "T_unloaded", "T_loaded"],
            columns=["L", "B", "T_unloaded", "T_loaded"],
        ),

        "C3b": pd.DataFrame(
            [
                [1.0, 0.75, 0.30, 0.45],
                [0.75, 1.0, 0.35, 0.60],
                [0.30, 0.35, 1.0, 0.75],
                [0.45, 0.60, 0.75, 1.0],
            ],
            index=["L", "B", "T_unloaded", "T_loaded"],
            columns=["L", "B", "T_unloaded", "T_loaded"],
        ),

        "C4": pd.DataFrame(
            [
                [1.0, 0.75, 0.30, 0.45],
                [0.75, 1.0, 0.35, 0.60],
                [0.30, 0.35, 1.0, 0.75],
                [0.45, 0.60, 0.75, 1.0],
            ],
            index=["L", "B", "T_unloaded", "T_loaded"],
            columns=["L", "B", "T_unloaded", "T_loaded"],
        ),
    }
    
    return fleet_composition, fleet_data, correlation_matrices