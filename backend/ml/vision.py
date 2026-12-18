"""Multimodal House Image Vision Encoder (Architectural Curb Appeal & Finish Scoring).

Provides:
1. ArchitecturalCVEncoder: fast, zero-GPU computer-vision extractor computing a 16-D
   perceptual & architectural embedding (facade geometry, natural light, landscaping,
   color harmony, structural contrast) in <15ms on any uploaded JPG/PNG/WebP photo.
2. VisionEncoder ABC: clean extensible interface for swapping in OpenCLIP / ConvNeXt /
   ResNet50 GPU embeddings in future scaling without changing downstream tabular fusion.
"""

from __future__ import annotations

import io
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import sobel

VISION_DIM = 16
VISION_FEATURE_NAMES: list[str] = [f"vis_emb_{i:02d}" for i in range(VISION_DIM)]


@dataclass
class VisualAssessment:
    """Interpretable visual property analysis + 16-D ML feature embedding."""

    overall_visual_score: float       # 0..100
    curb_appeal_score: float          # 0..100
    natural_light_score: float        # 0..100
    landscaping_score: float          # 0..100
    modern_finish_score: float        # 0..100
    visual_tier: str
    embedding: list[float]            # length VISION_DIM (16)
    encoder_name: str = "ArchitecturalCV-16D"
    image_dimensions: tuple[int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_visual_score": round(self.overall_visual_score, 1),
            "curb_appeal_score": round(self.curb_appeal_score, 1),
            "natural_light_score": round(self.natural_light_score, 1),
            "landscaping_score": round(self.landscaping_score, 1),
            "modern_finish_score": round(self.modern_finish_score, 1),
            "visual_tier": self.visual_tier,
            "encoder_name": self.encoder_name,
            "image_dimensions": list(self.image_dimensions) if self.image_dimensions else None,
        }


class VisionEncoder(ABC):
    """Abstract interface for house-photo encoders (supports CV or CLIP/ResNet backbones)."""

    @abstractmethod
    def encode_bytes(self, image_bytes: bytes) -> VisualAssessment:
        raise NotImplementedError


def _tier_from_score(score: float) -> str:
    if score >= 82.0:
        return "Luxury / Architect-Designed"
    if score >= 68.0:
        return "Modern / Renovated"
    if score >= 52.0:
        return "Well-Presented Standard"
    return "Original / Renovation Potential"


class ArchitecturalCVEncoder(VisionEncoder):
    """Fast, deterministic 16-D architectural & curb-appeal vision extractor."""

    def encode_bytes(self, image_bytes: bytes) -> VisualAssessment:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        orig_size = img.size
        resized = img.resize((256, 256), Image.Resampling.BILINEAR)
        rgb = np.asarray(resized, dtype=np.float32) / 255.0

        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b

        # HSV-like saturation & color balance
        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        sat = np.where(cmax > 1e-5, (cmax - cmin) / (cmax + 1e-5), 0.0)

        # Structural & architectural edge geometry (Sobel horizontal vs vertical)
        gx = sobel(lum, axis=1)
        gy = sobel(lum, axis=0)
        grad_mag = np.hypot(gx, gy)
        edge_density = float(np.mean(grad_mag > 0.18))
        horiz_ratio = float(np.mean(np.abs(gy)) / (np.mean(np.abs(gx)) + np.mean(np.abs(gy)) + 1e-5))

        # Composition zones: upper sky/glazing, middle facade, lower garden/driveway
        upper_lum = float(np.mean(lum[:85, :]))
        mid_lum = float(np.mean(lum[85:175, :]))
        lower_lum = float(np.mean(lum[175:, :]))

        # Landscaping / greenery (green dominance in lower/mid zones)
        green_mask = (g > r * 1.06) & (g > b * 1.06) & (sat > 0.14)
        greenery_ratio = float(np.mean(green_mask))

        # Modern neutral architectural palette (clean whites, warm greys, timber, glass)
        neutral_clean = (sat < 0.22) & (lum > 0.35) & (lum < 0.94)
        neutral_ratio = float(np.mean(neutral_clean))

        # Daylight brightness, dynamic range & warmth
        mean_lum = float(np.mean(lum))
        std_lum = float(np.std(lum))
        p90_lum = float(np.percentile(lum, 90))
        p10_lum = float(np.percentile(lum, 10))
        dynamic_range = float(p90_lum - p10_lum)
        warmth = float(np.mean(r - b))
        mean_sat = float(np.mean(sat))

        # Left-right balance / architectural symmetry
        left_half = lum[:, :128]
        right_half = np.fliplr(lum[:, 128:])
        symmetry = float(1.0 - np.mean(np.abs(left_half - right_half)))

        # Compute interpretable PropTech sub-scores (0..100)
        # Well-lit bright interiors/exteriors score high on natural light
        light_score = float(np.clip(45.0 + (mean_lum - 0.35) * 95.0 + dynamic_range * 22.0, 22.0, 98.0))
        # Balanced greenery (10%–35% garden/trees) scores high on landscaping
        green_target = 1.0 - min(abs(greenery_ratio - 0.22) / 0.25, 1.0)
        landscaping_score = float(np.clip(42.0 + green_target * 44.0 + min(greenery_ratio * 60.0, 12.0), 25.0, 96.0))
        # Clean neutral finishes + crisp architectural lines score high on modern finish
        modern_score = float(
            np.clip(38.0 + neutral_ratio * 42.0 + (1.0 - min(mean_sat, 0.6)) * 18.0 + (symmetry - 0.7) * 35.0, 24.0, 97.0)
        )
        # Curb appeal blends crisp structure, lighting, symmetry & finish
        curb_score = float(
            np.clip(
                35.0
                + min(edge_density * 140.0, 28.0)
                + (symmetry - 0.65) * 45.0
                + light_score * 0.24
                + landscaping_score * 0.14,
                25.0,
                98.0,
            )
        )
        overall = float(
            np.clip(0.32 * curb_score + 0.28 * modern_score + 0.24 * light_score + 0.16 * landscaping_score, 25.0, 98.0)
        )

        # Normalize key visual signal into a 16-D embedding compatible with our multimodal ML model
        z = (overall - 62.0) / 18.0
        emb = np.array(
            [
                round(z, 4),
                round((curb_score - 62.0) / 18.0, 4),
                round((modern_score - 62.0) / 18.0, 4),
                round((light_score - 62.0) / 18.0, 4),
                round((landscaping_score - 60.0) / 18.0, 4),
                round(mean_lum, 4),
                round(std_lum, 4),
                round(dynamic_range, 4),
                round(edge_density, 4),
                round(horiz_ratio, 4),
                round(greenery_ratio, 4),
                round(neutral_ratio, 4),
                round(symmetry, 4),
                round(warmth, 4),
                round(upper_lum - lower_lum, 4),
                round(mid_lum - mean_sat, 4),
            ],
            dtype=np.float32,
        )

        return VisualAssessment(
            overall_visual_score=overall,
            curb_appeal_score=curb_score,
            natural_light_score=light_score,
            landscaping_score=landscaping_score,
            modern_finish_score=modern_score,
            visual_tier=_tier_from_score(overall),
            embedding=emb.tolist(),
            encoder_name="ArchitecturalCV-16D (pluggable CLIP-ready)",
            image_dimensions=orig_size,
        )


def embedding_from_condition_score(visual_score: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Create a realistic 16-D visual embedding vector when training/predicting without an image."""
    noise = (lambda s: float(rng.normal(0.0, s))) if rng is not None else (lambda _s: 0.0)
    z = (visual_score - 62.0) / 18.0
    return np.array(
        [
            z + noise(0.15),
            z * 0.92 + noise(0.22),
            z * 0.88 + noise(0.22),
            z * 0.78 + noise(0.25),
            z * 0.65 + noise(0.30),
            np.clip(0.48 + z * 0.10 + noise(0.05), 0.1, 0.95),
            np.clip(0.20 + z * 0.02 + noise(0.03), 0.05, 0.45),
            np.clip(0.55 + z * 0.06 + noise(0.05), 0.15, 0.95),
            np.clip(0.22 + z * 0.04 + noise(0.04), 0.03, 0.65),
            np.clip(0.50 + noise(0.05), 0.2, 0.8),
            np.clip(0.18 + z * 0.04 + noise(0.05), 0.0, 0.6),
            np.clip(0.45 + z * 0.12 + noise(0.07), 0.05, 0.95),
            np.clip(0.76 + z * 0.06 + noise(0.04), 0.4, 0.98),
            np.clip(0.02 + noise(0.04), -0.25, 0.25),
            np.clip(0.08 + noise(0.05), -0.3, 0.4),
            np.clip(0.32 + z * 0.08 + noise(0.06), -0.2, 0.85),
        ],
        dtype=np.float32,
    )


DEFAULT_ENCODER = ArchitecturalCVEncoder()
