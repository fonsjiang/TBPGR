"""OpenPose keypoint conditioning utilities for TBPGR Module A.

Strictly separates training-time and inference-time pose conditioning to prevent
test-time target-pose leakage:
- Training adaptation: extracts OpenPose keypoints from real training images.
- Inference generation: uses an identity-independent canonical full-body
  standing-pose template so pose acts solely as an anatomical completeness prior.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw


# Standard 18-keypoint BODY_25 / COCO-OpenPose normalized coordinates (x, y) in [0, 1]
# representing an identity-independent canonical upright standing pedestrian.
CANONICAL_STANDING_KEYPOINTS: Dict[int, Tuple[float, float]] = {
    0: (0.50, 0.11),   # Nose
    1: (0.50, 0.20),   # Neck
    2: (0.37, 0.21),   # RShoulder
    3: (0.32, 0.36),   # RElbow
    4: (0.31, 0.50),   # RWrist
    5: (0.63, 0.21),   # LShoulder
    6: (0.68, 0.36),   # LElbow
    7: (0.69, 0.50),   # LWrist
    8: (0.42, 0.49),   # RHip
    9: (0.41, 0.70),   # RKnee
    10: (0.41, 0.90),  # RAnkle
    11: (0.58, 0.49),  # LHip
    12: (0.59, 0.70),  # LKnee
    13: (0.59, 0.90),  # LAnkle
    14: (0.46, 0.09),  # REye
    15: (0.54, 0.09),  # LEye
    16: (0.43, 0.11),  # REar
    17: (0.57, 0.11),  # LEar
}

OPENPOSE_LIMBS: List[Tuple[int, int, Tuple[int, int, int]]] = [
    (1, 2, (255, 0, 0)),
    (1, 5, (255, 85, 0)),
    (2, 3, (255, 170, 0)),
    (3, 4, (255, 255, 0)),
    (5, 6, (170, 255, 0)),
    (6, 7, (85, 255, 0)),
    (1, 8, (0, 255, 0)),
    (8, 9, (0, 255, 85)),
    (9, 10, (0, 255, 170)),
    (1, 11, (0, 255, 255)),
    (11, 12, (0, 170, 255)),
    (12, 13, (0, 85, 255)),
    (1, 0, (0, 0, 255)),
    (0, 14, (85, 0, 255)),
    (14, 16, (170, 0, 255)),
    (0, 15, (255, 0, 255)),
    (15, 17, (255, 0, 170)),
]


class CanonicalOpenPoseTemplate:
    """Renders an identity-independent full-body OpenPose skeleton image for test-time inference."""

    def __init__(self, width: int = 256, height: int = 512, line_width: int = 4) -> None:
        self.width = width
        self.height = height
        self.line_width = line_width

    def render(self, width: Optional[int] = None, height: Optional[int] = None) -> Image.Image:
        w = width or self.width
        h = height or self.height
        canvas = Image.new("RGB", (w, h), (0, 0, 0))
        draw = ImageDraw.Draw(canvas)

        pts = {idx: (int(x * w), int(y * h)) for idx, (x, y) in CANONICAL_STANDING_KEYPOINTS.items()}
        for a, b, color in OPENPOSE_LIMBS:
            draw.line([pts[a], pts[b]], fill=color, width=self.line_width)
        r = max(3, self.line_width)
        for idx, (px, py) in pts.items():
            color = OPENPOSE_LIMBS[idx % len(OPENPOSE_LIMBS)][2]
            draw.ellipse((px - r, py - r, px + r, py + r), fill=color)
        return canvas


class OpenPoseExtractor:
    """Training-time OpenPose skeleton extractor using `controlnet_aux` when installed.

    Falls back cleanly to the canonical standing skeleton if `controlnet_aux` is
    unavailable or offline.
    """

    def __init__(self, pretrained_repo: str = "lllyasviel/Annotators", device: str = "cpu") -> None:
        self.device = device
        self._detector = None
        self._fallback = CanonicalOpenPoseTemplate()
        try:
            from controlnet_aux import OpenposeDetector  # type: ignore

            self._detector = OpenposeDetector.from_pretrained(pretrained_repo)
        except Exception:
            self._detector = None

    def extract(self, image: Image.Image, target_size: Optional[Tuple[int, int]] = None) -> Image.Image:
        """Extract OpenPose skeleton image from a training pedestrian photograph."""
        if self._detector is not None:
            pose_img = self._detector(image)
            if target_size is not None:
                pose_img = pose_img.resize(target_size, Image.BICUBIC)
            return pose_img
        w, h = target_size if target_size is not None else image.size
        return self._fallback.render(width=w, height=h)
