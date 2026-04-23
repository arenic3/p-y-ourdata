#Bridge from semantic to latent space.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sonifier.classifier import ExpressionScores
from sonifier.features import ExpressionFeatures

#output gain and latent vector for the RAVE model
@dataclass(frozen=True)
class LatentState:
    vector: np.ndarray
    gain: float

#build semantic vector for expression scores
class LatentMapper:
    def __init__(self, target_channels: int) -> None:
        self.target_channels = target_channels

    def map(self, features: ExpressionFeatures, scores: ExpressionScores) -> LatentState:
        semantic_vector = np.array(
            [
                #valence
                (scores.happy + scores.shocked * 0.6)
                - (scores.sad + scores.angry * 0.8 + scores.confused * 0.4),
                #excitement
                (scores.chaotic + scores.shocked * 0.4 + scores.angry * 0.3)
                - scores.neutral,
                #facial geometry
                features.mouth_open * 1.25
                + features.jaw_drop * 0.8
                + features.brow_raise * 0.5
                - 0.50,
                #motion & pose
                features.motion * 2.0
                + abs(features.head_tilt) * 0.6
                + abs(features.head_turn) * 0.6
                - 0.10,
            ],
            dtype=np.float32,
        ) * 3# scale into tanh's expressive region
        projected_vector = project_latent(semantic_vector, self.target_channels)
        gain = clamp(
            0.12
            + scores.happy * 0.20
            + scores.angry * 0.15
            + scores.shocked * 0.15
            + scores.chaotic * 0.25
            + features.mouth_open * 0.15
            + features.motion * 0.12,
            0.05,
            0.90,
        )
        return LatentState(vector=projected_vector, gain=gain)

#semantic vector -> latent vector
def project_latent(base_vector: np.ndarray, target_channels: int) -> np.ndarray:
    if target_channels == len(base_vector):
        return np.tanh(base_vector).astype(np.float32)

    projected = np.zeros(target_channels, dtype=np.float32)
    channel_span = max(target_channels - 1, 1)
    for channel_index in range(target_channels):
        primary = base_vector[channel_index % len(base_vector)]
        secondary = base_vector[(channel_index + 1) % len(base_vector)]
        offset = (channel_index / channel_span) - 0.5
        projected[channel_index] = np.tanh(primary + secondary * 0.35 + offset * 0.08)
    return projected

#clamp
def clamp(value: float, minimum: float, maximum: float) -> float:
    return min(maximum, max(minimum, value))