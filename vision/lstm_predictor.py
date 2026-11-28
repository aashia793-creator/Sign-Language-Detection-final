"""
Optional LSTM Sequence Model Bridge for `language.ipynb` (98-word Keras model).
If `models/sign_language_model_100.keras` and `models/label_encoder.pkl` exist
(and TensorFlow is installed), this class buffers 25 frames of 126-dim Left+Right
hand landmarks and predicts dynamic motion sign words.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np


def encode_two_hands_126(
    hands_landmarks: List[List[Tuple[float, float, float]]],
    handedness: List[str],
) -> List[float]:
    """
    Replicates the exact feature encoding from `language.ipynb`:
    - 63 dims for Left hand + 63 dims for Right hand
    - Wrist-centered and max-abs normalized per hand
    """
    left_hand = [0.0] * 63
    right_hand = [0.0] * 63

    for idx, hand in enumerate(hands_landmarks[:2]):
        side = handedness[idx] if idx < len(handedness) else ("Right" if idx == 0 else "Left")
        wx, wy, wz = hand[0]
        pts: List[float] = []
        for x, y, z in hand:
            pts.extend([x - wx, y - wy, z - wz])
        max_val = max((abs(v) for v in pts), default=0.0)
        if max_val > 0.0:
            pts = [v / max_val for v in pts]
        if side == "Left":
            left_hand = pts
        else:
            right_hand = pts

    return left_hand + right_hand


class LSTMSequencePredictor:
    """Runs 25-frame sequence inference if Keras model + LabelEncoder are present."""

    def __init__(self, models_dir: str | Path, seq_len: int = 25) -> None:
        self.models_dir = Path(models_dir)
        self.seq_len = seq_len
        self.buffer: Deque[List[float]] = deque(maxlen=seq_len)
        self.model = None
        self.encoder = None
        self.available = False
        self.load_error: Optional[str] = None

        model_file = self.models_dir / "sign_language_model_100.keras"
        encoder_file = self.models_dir / "label_encoder.pkl"
        if model_file.exists() and encoder_file.exists():
            try:
                import joblib
                from tensorflow.keras.models import load_model

                self.model = load_model(str(model_file))
                self.encoder = joblib.load(str(encoder_file))
                self.available = True
            except Exception as exc:
                self.load_error = str(exc)

    def reset(self) -> None:
        self.buffer.clear()

    def push_and_predict(
        self,
        hands_landmarks: List[List[Tuple[float, float, float]]],
        handedness: List[str],
    ) -> Dict[str, object]:
        if not self.available or self.model is None or self.encoder is None:
            return {"label": None, "confidence": 0.0, "candidates": [], "source": "lstm_unavailable", "frames": len(self.buffer)}

        vec = encode_two_hands_126(hands_landmarks, handedness)
        self.buffer.append(vec)
        if len(self.buffer) < self.seq_len:
            return {
                "label": None,
                "confidence": 0.0,
                "candidates": [],
                "source": "lstm_buffering",
                "frames": len(self.buffer),
            }

        seq_arr = np.asarray([list(self.buffer)], dtype=np.float32)
        probs = self.model.predict(seq_arr, verbose=0)[0]
        top_idx = np.argsort(probs)[::-1][:3]
        candidates = [
            {
                "label": str(self.encoder.inverse_transform([int(i)])[0]).upper(),
                "confidence": round(float(probs[i]), 3),
                "source": "lstm_98",
            }
            for i in top_idx
        ]
        best = candidates[0]
        return {
            "label": best["label"] if best["confidence"] >= 0.55 else None,
            "confidence": best["confidence"],
            "candidates": candidates,
            "source": "lstm_98",
            "frames": len(self.buffer),
        }
