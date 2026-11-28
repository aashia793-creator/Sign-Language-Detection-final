"""
MediaPipe Hand Landmark Tracker & Stylized Skeleton Renderer.
Supports both MediaPipe Tasks HandLandmarker (mediapipe >= 0.10.30)
and legacy mp.solutions.hands if present.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# Standard 21-landmark hand bone connections
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
]


def ensure_hand_landmarker_model(models_dir: Path) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "hand_landmarker.task"
    if not model_path.exists() or model_path.stat().st_size < 100_000:
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(model_path))
    return model_path


class HandTracker:
    """Detects up to 2 hands and returns normalized 21x3 landmarks + draws stylized overlays."""

    def __init__(self, models_dir: str | Path, max_hands: int = 2) -> None:
        self.models_dir = Path(models_dir)
        self.max_hands = max_hands
        self._use_legacy = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")

        if self._use_legacy:
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_hands,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.55,
            )
            self._landmarker = None
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            model_path = ensure_hand_landmarker_model(self.models_dir)
            base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_hands=max_hands,
                min_hand_detection_confidence=0.55,
                min_hand_presence_confidence=0.55,
                min_tracking_confidence=0.55,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self._hands = None

    def process_with_handedness(
        self, bgr_frame: np.ndarray, draw: bool = True
    ) -> Tuple[np.ndarray, List[List[Tuple[float, float, float]]], List[str]]:
        """
        Detect hands in a BGR frame and return (annotated_bgr, hands_landmarks, handedness_list).
        """
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        hands_landmarks: List[List[Tuple[float, float, float]]] = []
        handedness: List[str] = []

        if self._use_legacy and self._hands is not None:
            res = self._hands.process(rgb)
            if res.multi_hand_landmarks:
                for idx, hand_lms in enumerate(res.multi_hand_landmarks):
                    hands_landmarks.append([(lm.x, lm.y, lm.z) for lm in hand_lms.landmark])
                    side = "Right"
                    if res.multi_handedness and idx < len(res.multi_handedness):
                        side = res.multi_handedness[idx].classification[0].label
                    handedness.append(side)
        elif self._landmarker is not None:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = self._landmarker.detect(mp_img)
            if res.hand_landmarks:
                for idx, hand_lms in enumerate(res.hand_landmarks):
                    hands_landmarks.append([(lm.x, lm.y, lm.z) for lm in hand_lms])
                    side = "Right"
                    if getattr(res, "handedness", None) and idx < len(res.handedness) and res.handedness[idx]:
                        side = res.handedness[idx][0].category_name
                    handedness.append(side)

        out = bgr_frame.copy() if draw else bgr_frame
        if draw and hands_landmarks:
            self._draw_hands(out, hands_landmarks)
        return out, hands_landmarks, handedness

    def process(self, bgr_frame: np.ndarray, draw: bool = True) -> Tuple[np.ndarray, List[List[Tuple[float, float, float]]]]:
        """
        Detect hands in a BGR frame.
        Returns (annotated_bgr_frame, list_of_hands_landmarks)
        where each hand is a list of 21 (x, y, z) tuples normalized to [0..1].
        """
        out, hands_landmarks, _ = self.process_with_handedness(bgr_frame, draw=draw)
        return out, hands_landmarks

    def _draw_hands(self, frame: np.ndarray, hands_landmarks: List[List[Tuple[float, float, float]]]) -> None:
        h, w = frame.shape[:2]
        fingertips = {4, 8, 12, 16, 20}

        for hand in hands_landmarks:
            pts_px = [(int(lm[0] * w), int(lm[1] * h)) for lm in hand]

            # Subtle bounding box around hand
            xs = [p[0] for p in pts_px]
            ys = [p[1] for p in pts_px]
            pad = 18
            x1, y1 = max(0, min(xs) - pad), max(0, min(ys) - pad)
            x2, y2 = min(w - 1, max(xs) + pad), min(h - 1, max(ys) + pad)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (238, 211, 34), 1, cv2.LINE_AA)

            # Bones in bright cyan
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, pts_px[a], pts_px[b], (238, 211, 34), 2, cv2.LINE_AA)

            # Landmarks (emerald fingertips, crisp white joints)
            for idx, (px, py) in enumerate(pts_px):
                if idx in fingertips:
                    cv2.circle(frame, (px, py), 6, (129, 185, 16), -1, cv2.LINE_AA)
                    cv2.circle(frame, (px, py), 7, (255, 255, 255), 1, cv2.LINE_AA)
                else:
                    cv2.circle(frame, (px, py), 4, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, (px, py), 4, (238, 211, 34), 1, cv2.LINE_AA)

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
        if self._landmarker is not None:
            self._landmarker.close()
