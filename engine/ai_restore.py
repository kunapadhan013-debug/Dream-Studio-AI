from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image


class AIRestoreEngine:
    """Identity-safe classical restore pipeline; no face synthesis."""

    @staticmethod
    def _to_bgr(image: Image.Image) -> np.ndarray:
        return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)

    @staticmethod
    def _to_pil(bgr: np.ndarray) -> Image.Image:
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def apply_global(self, image: Image.Image, mode: str, amount: float) -> Image.Image:
        bgr = self._to_bgr(image)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if mode == "exposure":
            factor = float(np.clip(2.0 ** (amount * 0.55), 0.68, 1.48))
            out = cv2.convertScaleAbs(bgr, alpha=factor, beta=0)

        elif mode == "highlights":
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
            l, a, bb = cv2.split(lab)
            lf = l.astype(np.float32) / 255.0
            weight = np.clip((lf - 0.55) / 0.45, 0.0, 1.0)
            lf -= weight * abs(amount) * 0.28
            out = cv2.cvtColor(
                cv2.merge([np.uint8(np.clip(lf * 255, 0, 255)), a, bb]),
                cv2.COLOR_LAB2BGR,
            )

        elif mode == "shadows":
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
            l, a, bb = cv2.split(lab)
            lf = l.astype(np.float32) / 255.0
            weight = np.clip((0.55 - lf) / 0.55, 0.0, 1.0)
            lf += weight * abs(amount) * 0.26
            out = cv2.cvtColor(
                cv2.merge([np.uint8(np.clip(lf * 255, 0, 255)), a, bb]),
                cv2.COLOR_LAB2BGR,
            )

        elif mode == "white_balance":
            arr = rgb.astype(np.float32)
            means = arr.reshape(-1, 3).mean(axis=0)
            target = float(np.mean(means))
            gains = np.clip(target / np.maximum(means, 1.0), 0.88, 1.12)
            corrected = arr * (1.0 - amount) + (arr * gains) * amount
            out = cv2.cvtColor(
                np.uint8(np.clip(corrected, 0, 255)), cv2.COLOR_RGB2BGR
            )

        elif mode == "noise":
            strength = int(np.clip(3 + amount * 7, 3, 10))
            denoised = cv2.fastNlMeansDenoisingColored(
                bgr, None, strength, strength, 7, 21
            )
            # Restore a small amount of high-frequency texture.
            detail = cv2.subtract(bgr, cv2.GaussianBlur(bgr, (0, 0), 1.0))
            out = cv2.addWeighted(denoised, 1.0, detail, 0.18, 0)

        elif mode == "sharpness":
            blur = cv2.GaussianBlur(bgr, (0, 0), 1.1)
            out = cv2.addWeighted(
                bgr, 1.0 + amount * 0.50, blur, -amount * 0.50, 0
            )

        else:
            return image.copy()

        return self._to_pil(np.uint8(np.clip(out, 0, 255)))

    def restore_global(
        self, image: Image.Image, decision: dict[str, Any]
    ) -> tuple[Image.Image, list[dict[str, Any]], list[str]]:
        result = image.copy()
        operations: list[dict[str, Any]] = []
        labels: list[str] = []

        mapping = (
            ("exposure", "Exposure correction"),
            ("highlights", "Highlight recovery"),
            ("shadows", "Shadow recovery"),
            ("white_balance", "White balance"),
            ("denoise", "Texture-safe noise removal"),
            ("sharpen", "Detail recovery"),
        )
        engine_mode = {"denoise": "noise", "sharpen": "sharpness"}

        for decision_key, label in mapping:
            amount = float(decision.get(decision_key, 0.0))
            if not amount:
                continue
            mode = engine_mode.get(decision_key, decision_key)
            result = self.apply_global(result, mode, amount)
            operations.append({"type": "global", "mode": mode, "amount": amount})
            labels.append(label)

        return result, operations, labels

    @staticmethod
    def smart_upscale(
        image: Image.Image,
        factor: int = 2,
        max_dimension: int = 7680,
    ) -> Image.Image:
        """High-quality non-generative upscale, capped near 8K long edge."""
        factor = max(1, min(int(factor), 4))
        if factor == 1:
            return image.copy()

        width, height = image.size
        scale = min(float(factor), max_dimension / max(width, height))
        if scale <= 1.0:
            return image.copy()

        new_size = (
            max(1, int(round(width * scale))),
            max(1, int(round(height * scale))),
        )
        upscaled = image.resize(new_size, Image.Resampling.LANCZOS)
        bgr = AIRestoreEngine._to_bgr(upscaled)
        blur = cv2.GaussianBlur(bgr, (0, 0), 0.8)
        sharpened = cv2.addWeighted(bgr, 1.20, blur, -0.20, 0)
        return AIRestoreEngine._to_pil(np.uint8(np.clip(sharpened, 0, 255)))
