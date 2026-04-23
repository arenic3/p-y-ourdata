#Hardcoded rules for classifying facial expression based on features.

from __future__ import annotations

from dataclasses import dataclass

from sonifier.features import ExpressionFeatures

#labels
@dataclass(frozen=True)
class ExpressionScores:
    happy: float
    angry: float
    neutral: float
    chaotic: float
    sad: float
    confused: float
    shocked: float

    def as_dict(self) -> dict[str, float]:
        return {
            "happy": self.happy,
            "angry": self.angry,
            "neutral": self.neutral,
            "chaotic": self.chaotic,
            "sad": self.sad,
            "confused": self.confused,
            "shocked": self.shocked,
        }

    @property
    def dominant_label(self) -> str:
        return max(self.as_dict().items(), key=lambda item: item[1])[0]

#rules for classing into labels
class RuleBasedExpressionClassifier:
    def __init__(self, smoothing: float = 0.22) -> None:
        self.smoothing = smoothing
        self._previous_scores = ExpressionScores(
            happy=0.04, angry=0.04, neutral=0.70, chaotic=0.04,
            sad=0.06, confused=0.06, shocked=0.06,
        )

    def classify(self, features: ExpressionFeatures) -> ExpressionScores:
        happy = clamp(
            features.smile_curve * 1.20
            + features.smile_curve * features.mouth_width * 0.80,
            0.0,
            1.0,
        )
        angry = clamp(
            features.brow_furrow * 0.80
            + features.brow_furrow * (1.0 - features.eye_open) * 0.70
            + features.brow_furrow * (1.0 - features.mouth_width) * 0.40,
            0.0,
            1.0,
        )
        sad = clamp(
            features.brow_furrow * (1.0 - features.smile_curve) * 1.35
            + features.brow_furrow * features.jaw_drop * 0.60,
            0.0,
            1.0,
        )
        confused = clamp(
            abs(features.head_tilt) * 0.90
            + abs(features.head_tilt) * features.brow_furrow * 0.60
            + features.brow_raise * features.brow_furrow * 0.50,
            0.0,
            1.0,
        )
        shocked = clamp(
            features.brow_raise * 0.35
            + features.mouth_open * 0.25
            + features.brow_raise * features.mouth_open * 1.75,
            0.0,
            1.0,
        )
        chaotic = clamp(
            features.motion * 0.80
            + features.mouth_open * 0.20
            + abs(features.head_tilt) * 0.20
            + abs(features.head_turn) * 0.20
            + max(happy, angry, shocked) * 0.35,
            0.0,
            1.0,
        )
        neutral = clamp(
            1.0 - max(happy, angry, sad, confused, shocked, chaotic) * 1.80,
            0.01,
            1.0,
        )

        raw_scores = normalize_scores(
            ExpressionScores(
                happy=happy, angry=angry, neutral=neutral, chaotic=chaotic,
                sad=sad, confused=confused, shocked=shocked,
            )
        )
        smoothed_scores = ExpressionScores(
            **{k: blend(getattr(self._previous_scores, k), getattr(raw_scores, k), self.smoothing)
               for k in raw_scores.as_dict()}
        )
        self._previous_scores = normalize_scores(smoothed_scores)
        return sharpen(self._previous_scores)

#ensure class weights sum to 1
def normalize_scores(scores: ExpressionScores) -> ExpressionScores:
    values = scores.as_dict()
    total = sum(values.values()) or 1.0
    return ExpressionScores(**{k: v / total for k, v in values.items()})


import math as _math

#softmax: amplifies the winner, suppresses the rest.
def sharpen(scores: ExpressionScores, temperature: float = 0.12) -> ExpressionScores:
    values = scores.as_dict()
    exps = {k: _math.exp(v / temperature) for k, v in values.items()}
    total = sum(exps.values()) or 1.0
    return ExpressionScores(**{k: v / total for k, v in exps.items()})

#smooth
def blend(previous_value: float, current_value: float, smoothing: float) -> float:
    return previous_value * (1.0 - smoothing) + current_value * smoothing

#clamp
def clamp(value: float, minimum: float, maximum: float) -> float:
    return min(maximum, max(minimum, value))