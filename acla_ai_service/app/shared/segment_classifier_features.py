"""Raw telemetry inputs for the segment cropper and classifier."""

import math
from typing import List

import pandas as pd


SEGMENT_CROPPER_FEATURES: List[str] = [
    "Graphics_normalized_car_position",
    "Graphics_player_pos_x",
    "Graphics_player_pos_y",
    "Graphics_player_pos_z",
    "Physics_speed_kmh",
    "Physics_gas",
    "Physics_brake",
    "Physics_steer_angle",
    "Physics_gear",
    "Physics_rpm",
    "Physics_roll",
    "Physics_pitch",
    "Physics_g_force_x",
    "Physics_g_force_y",
    "Physics_g_force_z",
    "Physics_velocity_x",
    "Physics_velocity_y",
    "Physics_velocity_z",
]

SEGMENT_CLASSIFIER_FEATURES: List[str] = [
    *SEGMENT_CROPPER_FEATURES,
    "Physics_heading",  # Yaw in radians.
]


def compute_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Append the same first-order differences during training and inference."""
    differences = df.diff().fillna(0)
    if "Physics_heading" in differences:
        yaw_delta = differences["Physics_heading"]
        differences["Physics_heading"] = (yaw_delta + math.pi) % math.tau - math.pi
    return pd.concat([df, differences.add_suffix("_diff")], axis=1)


__all__ = ["SEGMENT_CLASSIFIER_FEATURES", "SEGMENT_CROPPER_FEATURES", "compute_derived_features"]
