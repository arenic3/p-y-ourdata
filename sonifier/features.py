#Facial features, computed from mediapipe landmarks and stored as geometric ratios.

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

LANDMARKS = {
    "upper_lip": 13,
    "lower_lip": 14,
    "mouth_left": 61,
    "mouth_right": 291,
    "left_eye_outer": 33,
    "left_eye_inner": 133,
    "left_eye_upper": 159,
    "left_eye_lower": 145,
    "right_eye_outer": 263,
    "right_eye_inner": 362,
    "right_eye_upper": 386,
    "right_eye_lower": 374,
    "left_brow": 105,
    "right_brow": 334,
    "left_brow_inner": 107,
    "right_brow_inner": 336,
    "chin": 152,
    "forehead": 10,
    "nose_tip": 1,
}

#feature vector
@dataclass(frozen=True)
class ExpressionFeatures:
    mouth_open: float
    mouth_width: float
    smile_curve: float
    eye_open: float
    brow_raise: float
    brow_furrow: float
    jaw_drop: float
    head_tilt: float
    head_turn: float
    motion: float

    def as_dict(self) -> dict[str, float]:
        return {
            "mouth_open": self.mouth_open,
            "mouth_width": self.mouth_width,
            "smile_curve": self.smile_curve,
            "eye_open": self.eye_open,
            "brow_raise": self.brow_raise,
            "brow_furrow": self.brow_furrow,
            "jaw_drop": self.jaw_drop,
            "head_tilt": self.head_tilt,
            "head_turn": self.head_turn,
            "motion": self.motion,
        }

#extract features from mediapipe landmarks
def extract_features(
    landmarks: Sequence,
    frame_width: int,
    frame_height: int,
    previous_features: ExpressionFeatures | None = None,
) -> ExpressionFeatures:
    face_height = point_distance(
        point_at(landmarks, "forehead", frame_width, frame_height),
        point_at(landmarks, "chin", frame_width, frame_height),
    )
    face_width = point_distance(
        point_at(landmarks, "left_eye_outer", frame_width, frame_height),
        point_at(landmarks, "right_eye_outer", frame_width, frame_height),
    )

    mouth_open_ratio = feature_ratio(
        landmarks,
        "upper_lip",
        "lower_lip",
        face_height,
        frame_width,
        frame_height,
    )
    mouth_width_ratio = feature_ratio(
        landmarks,
        "mouth_left",
        "mouth_right",
        face_width,
        frame_width,
        frame_height,
    )
    smile_curve_raw = mouth_smile_curve(landmarks, frame_width, frame_height, face_height)
    eye_open_ratio = average(
        eye_aspect_ratio(
            landmarks,
            "left_eye_upper",
            "left_eye_lower",
            "left_eye_outer",
            "left_eye_inner",
            frame_width,
            frame_height,
        ),
        eye_aspect_ratio(
            landmarks,
            "right_eye_upper",
            "right_eye_lower",
            "right_eye_inner",
            "right_eye_outer",
            frame_width,
            frame_height,
        ),
    )
    brow_raise_ratio = average(
        brow_to_eye_distance(
            landmarks,
            "left_brow",
            "left_eye_upper",
            "left_eye_lower",
            face_height,
            frame_width,
            frame_height,
        ),
        brow_to_eye_distance(
            landmarks,
            "right_brow",
            "right_eye_upper",
            "right_eye_lower",
            face_height,
            frame_width,
            frame_height,
        ),
    )
    brow_furrow_ratio = 1.0 - normalize(
        feature_ratio(
            landmarks,
            "left_brow_inner",
            "right_brow_inner",
            face_width,
            frame_width,
            frame_height,
        ),
        0.18,
        0.42,
    )
    jaw_drop_ratio = feature_ratio(
        landmarks,
        "upper_lip",
        "chin",
        face_height,
        frame_width,
        frame_height,
    )

    left_eye_center = midpoint(
        point_at(landmarks, "left_eye_outer", frame_width, frame_height),
        point_at(landmarks, "left_eye_inner", frame_width, frame_height),
    )
    right_eye_center = midpoint(
        point_at(landmarks, "right_eye_outer", frame_width, frame_height),
        point_at(landmarks, "right_eye_inner", frame_width, frame_height),
    )
    head_tilt = clamp((left_eye_center[1] - right_eye_center[1]) / max(face_width, 1.0), -0.24, 0.24) / 0.24

    nose_tip = point_at(landmarks, "nose_tip", frame_width, frame_height)
    mouth_center = midpoint(
        point_at(landmarks, "mouth_left", frame_width, frame_height),
        point_at(landmarks, "mouth_right", frame_width, frame_height),
    )
    head_turn = clamp((nose_tip[0] - mouth_center[0]) / max(face_width * 0.22, 1.0), -1.0, 1.0)

    current_features = ExpressionFeatures(
        mouth_open=normalize(mouth_open_ratio, 0.015, 0.12),
        mouth_width=normalize(mouth_width_ratio, 0.30, 0.58),
        smile_curve=normalize(smile_curve_raw, -0.01, 0.1),
        eye_open=normalize(eye_open_ratio, 0.08, 0.32),
        brow_raise=normalize(brow_raise_ratio, 0.015, 0.12),
        brow_furrow=clamp(brow_furrow_ratio, 0.0, 1.0),
        jaw_drop=normalize(jaw_drop_ratio, 0.24, 0.60),
        head_tilt=head_tilt,
        head_turn=head_turn,
        motion=0.0,
    )

    motion = 0.0
    if previous_features is not None:
        previous_values = previous_features.as_dict()
        current_values = current_features.as_dict()
        motion = average(
            *[
                abs(current_values[name] - previous_values[name])
                for name in current_values
                if name != "motion"
            ]
        )

    feature_values = current_features.as_dict()
    feature_values["motion"] = clamp(motion, 0.0, 1.0)
    return ExpressionFeatures(**feature_values)

#helper function for geometric calculations and normalization
def point_at(landmarks: Sequence, name: str, frame_width: int, frame_height: int) -> np.ndarray:
    landmark = landmarks[LANDMARKS[name]]
    return np.array([landmark.x * frame_width, landmark.y * frame_height], dtype=np.float32)

#helper function for geometric calculations and normalization
def feature_ratio(
    landmarks: Sequence,
    first_name: str,
    second_name: str,
    base: float,
    frame_width: int,
    frame_height: int,
) -> float:
    return point_distance(
        point_at(landmarks, first_name, frame_width, frame_height),
        point_at(landmarks, second_name, frame_width, frame_height),
    ) / max(base, 1.0)

#helper function for geometric calculations and normalization
def mouth_smile_curve(
    landmarks: Sequence,
    frame_width: int,
    frame_height: int,
    face_height: float,
) -> float:
    mouth_left = point_at(landmarks, "mouth_left", frame_width, frame_height)
    mouth_right = point_at(landmarks, "mouth_right", frame_width, frame_height)
    upper_lip = point_at(landmarks, "upper_lip", frame_width, frame_height)
    lower_lip = point_at(landmarks, "lower_lip", frame_width, frame_height)
    mouth_center_y = float((upper_lip[1] + lower_lip[1]) / 2.0)
    corner_y = float((mouth_left[1] + mouth_right[1]) / 2.0)
    return (mouth_center_y - corner_y) / max(face_height, 1.0)

#helper function for geometric calculations and normalization
def eye_aspect_ratio(
    landmarks: Sequence,
    upper_name: str,
    lower_name: str,
    outer_name: str,
    inner_name: str,
    frame_width: int,
    frame_height: int,
) -> float:
    vertical = point_distance(
        point_at(landmarks, upper_name, frame_width, frame_height),
        point_at(landmarks, lower_name, frame_width, frame_height),
    )
    horizontal = point_distance(
        point_at(landmarks, outer_name, frame_width, frame_height),
        point_at(landmarks, inner_name, frame_width, frame_height),
    )
    return vertical / max(horizontal, 1.0)

#helper function for geometric calculations and normalization
def brow_to_eye_distance(
    landmarks: Sequence,
    brow_name: str,
    upper_eye_name: str,
    lower_eye_name: str,
    face_height: float,
    frame_width: int,
    frame_height: int,
) -> float:
    brow_point = point_at(landmarks, brow_name, frame_width, frame_height)
    eye_center = midpoint(
        point_at(landmarks, upper_eye_name, frame_width, frame_height),
        point_at(landmarks, lower_eye_name, frame_width, frame_height),
    )
    return (eye_center[1] - brow_point[1]) / max(face_height, 1.0)

#helper function for geometric calculations and normalization
def midpoint(first_point: np.ndarray, second_point: np.ndarray) -> np.ndarray:
    return (first_point + second_point) / 2.0

#helper function for geometric calculations and normalization
def point_distance(first_point: np.ndarray, second_point: np.ndarray) -> float:
    return float(np.linalg.norm(first_point - second_point))

#helper function for geometric calculations and normalization
def normalize(value: float, minimum: float, maximum: float) -> float:
    if maximum <= minimum:
        return 0.0
    return clamp((value - minimum) / (maximum - minimum), 0.0, 1.0)

#helper function for geometric calculations and normalization
def average(*values: float) -> float:
    return float(sum(values) / max(len(values), 1))

#helper function for geometric calculations and normalization
def clamp(value: float, minimum: float, maximum: float) -> float:
    return float(min(maximum, max(minimum, value)))