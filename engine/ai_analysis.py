from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class AnalysisReport:
    width: int
    height: int
    megapixels: float
    mean_luma: float
    dynamic_range: float
    highlight_ratio: float
    shadow_ratio: float
    noise_value: float
    sharpness_value: float
    white_balance_spread: float
    warm_cast: float
    exposure: str
    highlights: str
    shadows: str
    white_balance: str
    noise: str
    sharpness: str
    faces: list[dict[str, Any]]
    persons: int
    dark_faces: list[int]
    bright_faces: list[int]
    score: int
    quality: str
    complexity: str
    upscale_recommended: bool
    upscale_factor: int
    recommendations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AIAnalysisEngine:
    """Conservative full-photo analysis. It does not alter the image."""

    def __init__(
        self,
        face_detector: Callable[[Image.Image], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.face_detector = face_detector

    @staticmethod
    def _classify_exposure(mean_luma: float) -> str:
        if mean_luma < 82:
            return "Low"
        if mean_luma > 190:
            return "High"
        return "Good"

    def analyze(self, image: Image.Image) -> dict[str, Any]:
        image = image.convert("RGB")
        rgb = np.asarray(image)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        mean_luma = float(gray.mean())
        p01, p99 = np.percentile(gray, (1, 99))
        dynamic_range = float(p99 - p01)
        highlight_ratio = float(np.mean(gray >= 245))
        shadow_ratio = float(np.mean(gray <= 25))

        means = rgb.reshape(-1, 3).mean(axis=0)
        wb_spread = float(means.max() - means.min())
        warm_cast = float(means[0] - means[2])

        sharpness_value = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        smooth = cv2.GaussianBlur(gray, (3, 3), 0)
        noise_value = float(
            np.mean(np.abs(gray.astype(np.float32) - smooth.astype(np.float32)))
        )

        faces = self.face_detector(image) if self.face_detector else []
        brightness = [float(face.get("brightness", 0.0)) for face in faces]
        dark_faces = [i for i, value in enumerate(brightness) if value < 82]
        bright_faces = [i for i, value in enumerate(brightness) if value > 205]

        exposure = self._classify_exposure(mean_luma)
        highlights = (
            "Good" if highlight_ratio < 0.045
            else "High" if highlight_ratio < 0.12
            else "Clipped"
        )
        shadows = (
            "Good" if shadow_ratio < 0.10
            else "High" if shadow_ratio < 0.22
            else "Crushed"
        )
        if wb_spread < 14:
            white_balance = "Good"
        elif warm_cast > 8:
            white_balance = "Warm"
        elif warm_cast < -8:
            white_balance = "Cool"
        else:
            white_balance = "Color cast"

        noise = (
            "Low" if noise_value < 3.0
            else "Medium" if noise_value < 6.5
            else "High"
        )
        sharpness = (
            "Good" if sharpness_value >= 115
            else "Soft" if sharpness_value >= 55
            else "Blurred"
        )

        megapixels = image.width * image.height / 1_000_000.0
        upscale_recommended = megapixels < 5.0 or min(image.size) < 1600
        upscale_factor = 1
        if upscale_recommended:
            upscale_factor = 4 if megapixels < 1.5 else 2

        penalties = 0.0
        penalties += min(24, abs(mean_luma - 137) * 0.20)
        penalties += min(20, highlight_ratio * 150)
        penalties += min(18, shadow_ratio * 90)
        penalties += min(12, wb_spread * 0.45)
        penalties += 0 if noise == "Low" else 6 if noise == "Medium" else 13
        penalties += 0 if sharpness == "Good" else 7 if sharpness == "Soft" else 17
        penalties += len(dark_faces) * 3 + len(bright_faces) * 4
        score = int(np.clip(round(100 - penalties), 15, 100))

        issue_count = sum([
            exposure != "Good",
            highlights != "Good",
            shadows != "Good",
            white_balance != "Good",
            noise != "Low",
            sharpness != "Good",
            bool(dark_faces),
            bool(bright_faces),
        ])
        complexity = (
            "Easy" if issue_count <= 2
            else "Medium" if issue_count <= 5
            else "Difficult"
        )

        recommendations: list[str] = []
        if exposure == "Low":
            recommendations.append("Raise exposure gently")
        elif exposure == "High":
            recommendations.append("Reduce exposure")
        if highlights != "Good":
            recommendations.append("Recover highlights")
        if shadows != "Good":
            recommendations.append("Lift shadows carefully")
        if white_balance != "Good":
            recommendations.append(f"Correct {white_balance.lower()} white balance")
        if noise != "Low":
            recommendations.append("Apply texture-preserving noise reduction")
        if sharpness != "Good":
            recommendations.append("Recover detail conservatively")
        if dark_faces:
            recommendations.append(f"Correct {len(dark_faces)} dark face(s)")
        if bright_faces:
            recommendations.append(f"Protect {len(bright_faces)} bright face(s)")
        if faces:
            recommendations.append("Apply natural identity-safe face restore")
        else:
            recommendations.append("No verified face found; process full photo only")
        if upscale_recommended:
            recommendations.append(f"Smart {upscale_factor}x upscale recommended")
        if not recommendations:
            recommendations.append("Minimal correction only")

        report = AnalysisReport(
            width=image.width,
            height=image.height,
            megapixels=round(megapixels, 2),
            mean_luma=round(mean_luma, 2),
            dynamic_range=round(dynamic_range, 2),
            highlight_ratio=round(highlight_ratio, 5),
            shadow_ratio=round(shadow_ratio, 5),
            noise_value=round(noise_value, 3),
            sharpness_value=round(sharpness_value, 2),
            white_balance_spread=round(wb_spread, 2),
            warm_cast=round(warm_cast, 2),
            exposure=exposure,
            highlights=highlights,
            shadows=shadows,
            white_balance=white_balance,
            noise=noise,
            sharpness=sharpness,
            faces=faces,
            persons=len(faces),
            dark_faces=dark_faces,
            bright_faces=bright_faces,
            score=score,
            quality=(
                "Excellent" if score >= 90
                else "Good" if score >= 75
                else "Needs correction" if score >= 55
                else "Strong correction needed"
            ),
            complexity=complexity,
            upscale_recommended=upscale_recommended,
            upscale_factor=upscale_factor,
            recommendations=recommendations,
        )
        return report.to_dict()
