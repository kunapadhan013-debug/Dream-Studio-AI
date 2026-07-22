from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class RestoreDecision:
    exposure: float = 0.0
    highlights: float = 0.0
    shadows: float = 0.0
    white_balance: float = 0.0
    denoise: float = 0.0
    sharpen: float = 0.0
    face_restore: float = 0.0
    dark_face_strength: float = 0.0
    upscale_factor: int = 1
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DecisionEngine:
    """Turns analysis into conservative, explainable actions."""

    def decide(self, report: dict[str, Any], quality_mode: str = "Balanced") -> dict[str, Any]:
        multiplier = {
            "Fast": 0.72,
            "Balanced": 1.0,
            "Premium": 1.12,
        }.get(quality_mode, 1.0)

        decision = RestoreDecision(
            exposure=(
                0.42 * multiplier if report["exposure"] == "Low"
                else -0.34 * multiplier if report["exposure"] == "High"
                else 0.0
            ),
            highlights=(
                0.58 * multiplier if report["highlights"] == "Clipped"
                else 0.38 * multiplier if report["highlights"] == "High"
                else 0.0
            ),
            shadows=(
                0.52 * multiplier if report["shadows"] == "Crushed"
                else 0.34 * multiplier if report["shadows"] == "High"
                else 0.0
            ),
            white_balance=0.72 * multiplier if report["white_balance"] != "Good" else 0.0,
            denoise=(
                0.58 * multiplier if report["noise"] == "High"
                else 0.34 * multiplier if report["noise"] == "Medium"
                else 0.0
            ),
            sharpen=(
                0.28 * multiplier if report["sharpness"] == "Blurred"
                else 0.42 * multiplier if report["sharpness"] == "Soft"
                else 0.0
            ),
            face_restore=0.42 * multiplier if report["faces"] else 0.0,
            dark_face_strength=0.78 * multiplier if report["dark_faces"] else 0.0,
            upscale_factor=int(report["upscale_factor"]) if report["upscale_recommended"] else 1,
            confidence=max(0.45, min(0.99, report["score"] / 100.0)),
        )
        result = decision.to_dict()
        result["quality_mode"] = quality_mode
        result["actions"] = [
            key for key, value in result.items()
            if key not in {"confidence", "quality_mode", "actions"}
            and ((isinstance(value, (int, float)) and value not in {0, 1}) or value > 1)
        ]
        return result
