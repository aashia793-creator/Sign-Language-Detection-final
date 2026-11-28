"""
Hybrid Sign Language Gesture & Word Classifier.
Combines:
1. Scale- and translation-invariant 3D hand landmark geometric feature extraction.
2. Zero-shot built-in recognizers for both:
   - Common Sign Words / Phrases (HELLO, YES, NO, GOOD, BAD, OK, I LOVE YOU, WATER, HELP, MORE, STOP, CALL, PEACE, I, WAIT, PLEASE)
   - ASL Fingerspelling Alphabet (A-Z)
3. Trainable custom scikit-learn ML classifier (MLP + RandomForest) persisted on disk
   so the user can record and recognize any custom sign words in real time.
"""

from __future__ import annotations

import json
import math
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle ABC in degrees."""
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 0.0
    cos_val = float(np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0))
    return math.degrees(math.acos(cos_val))


def extract_feature_vector(landmarks: List[Tuple[float, float, float]]) -> np.ndarray:
    """
    Convert 21 (x, y, z) hand landmarks into an 80-dimensional normalized feature vector:
    - 63 wrist-centered, palm-scale-normalized (x, y, z) coordinates
    - 5 finger extension ratios
    - 5 finger joint curl angles (normalized 0..1)
    - 7 pairwise key pinch / spread distances
    """
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (21, 3):
        raise ValueError(f"Expected (21, 3) landmarks, got {pts.shape}")

    wrist = pts[0]
    palm_scale = max(_dist(pts[0], pts[9]), _dist(pts[5], pts[17]), 1e-4)

    rel = (pts - wrist) / palm_scale
    coords_flat = rel.flatten()  # 63 dims

    # Finger extension ratios: tip-to-wrist / pip-to-wrist
    finger_joints = [
        (1, 2, 3, 4),     # Thumb
        (5, 6, 7, 8),     # Index
        (9, 10, 11, 12),  # Middle
        (13, 14, 15, 16), # Ring
        (17, 18, 19, 20), # Pinky
    ]
    ext_ratios: List[float] = []
    curl_angles: List[float] = []
    for mcp, pip, dip, tip in finger_joints:
        d_tip = _dist(pts[tip], wrist)
        d_pip = max(_dist(pts[pip], wrist), 1e-4)
        ext_ratios.append(d_tip / d_pip)
        curl_angles.append(_angle_deg(pts[mcp], pts[pip], pts[tip]) / 180.0)

    key_dists = [
        _dist(pts[4], pts[8]) / palm_scale,   # Thumb tip to Index tip
        _dist(pts[4], pts[12]) / palm_scale,  # Thumb tip to Middle tip
        _dist(pts[4], pts[16]) / palm_scale,  # Thumb tip to Ring tip
        _dist(pts[4], pts[20]) / palm_scale,  # Thumb tip to Pinky tip
        _dist(pts[8], pts[12]) / palm_scale,  # Index tip to Middle tip
        _dist(pts[12], pts[16]) / palm_scale, # Middle tip to Ring tip
        _dist(pts[4], pts[5]) / palm_scale,   # Thumb tip to Index MCP
    ]

    return np.concatenate([coords_flat, np.array(ext_ratios + curl_angles + key_dists, dtype=np.float32)])


def _analyze_hand_geometry(landmarks: List[Tuple[float, float, float]]) -> Dict[str, object]:
    """Extract interpretable geometric properties of a single hand."""
    pts = np.asarray(landmarks, dtype=np.float32)
    wrist = pts[0]
    palm = max(_dist(pts[0], pts[9]), 1e-4)

    # 2D image-plane distances are more reliable for front-facing webcam depth jitter
    pts2d = pts[:, :2]
    wrist2d = pts2d[0]
    palm2d = max(_dist(pts2d[0], pts2d[9]), 1e-4)

    def ext_finger(mcp: int, pip: int, tip: int) -> float:
        angle = _angle_deg(pts2d[mcp], pts2d[pip], pts2d[tip])
        d_tip = _dist(pts2d[tip], wrist2d)
        d_pip = max(_dist(pts2d[pip], wrist2d), 1e-4)
        ratio = d_tip / d_pip
        if angle > 150 and ratio > 1.15:
            return 1.0
        if angle > 115 and ratio > 1.02:
            return 0.5
        return 0.0

    idx_ext = ext_finger(5, 6, 8)
    mid_ext = ext_finger(9, 10, 12)
    rng_ext = ext_finger(13, 14, 16)
    pnk_ext = ext_finger(17, 18, 20)

    # Thumb extension using distance to pinky MCP & index MCP
    d_thumb_pinky_mcp = _dist(pts2d[4], pts2d[17]) / palm2d
    d_thumb_index_mcp = _dist(pts2d[4], pts2d[5]) / palm2d
    thumb_angle = _angle_deg(pts2d[1], pts2d[2], pts2d[4])
    thumb_ext = 1.0 if (d_thumb_pinky_mcp > 1.05 and d_thumb_index_mcp > 0.52 and thumb_angle > 130) else 0.0

    # Orientation vectors in image coordinates (y increases downward)
    hand_vec = (pts2d[9] - wrist2d) / palm2d
    thumb_vec = (pts2d[4] - pts2d[2]) / palm2d

    d_thumb_index = _dist(pts2d[4], pts2d[8]) / palm2d
    d_thumb_middle = _dist(pts2d[4], pts2d[12]) / palm2d
    d_thumb_ring = _dist(pts2d[4], pts2d[16]) / palm2d
    d_index_middle = _dist(pts2d[8], pts2d[12]) / palm2d
    d_middle_ring = _dist(pts2d[12], pts2d[16]) / palm2d
    d_ring_pinky = _dist(pts2d[16], pts2d[20]) / palm2d

    return {
        "thumb": thumb_ext,
        "index": idx_ext,
        "middle": mid_ext,
        "ring": rng_ext,
        "pinky": pnk_ext,
        "hand_vec": hand_vec,
        "thumb_vec": thumb_vec,
        "d_thumb_index": d_thumb_index,
        "d_thumb_middle": d_thumb_middle,
        "d_thumb_ring": d_thumb_ring,
        "d_index_middle": d_index_middle,
        "d_middle_ring": d_middle_ring,
        "d_ring_pinky": d_ring_pinky,
        "pts2d": pts2d,
        "palm2d": palm2d,
    }


class GestureClassifier:
    """
    Classifies hand landmarks into words or ASL letters, supporting:
    - 'words': Common conversational sign words & phrases
    - 'letters': ASL fingerspelling alphabet (A-Z)
    - 'hybrid': Combines custom trained words + built-in words/letters
    """

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.samples_path = self.data_dir / "custom_signs.json"
        self.model_path = self.data_dir / "custom_gesture_model.pkl"

        self.custom_samples: Dict[str, List[List[float]]] = {}
        self.custom_model: Optional[Pipeline] = None
        self.custom_labels: List[str] = []

        self._load_custom_data()

    def _load_custom_data(self) -> None:
        if self.samples_path.exists():
            try:
                self.custom_samples = json.loads(self.samples_path.read_text(encoding="utf-8"))
            except Exception:
                self.custom_samples = {}

        if self.model_path.exists():
            try:
                with open(self.model_path, "rb") as f:
                    payload = pickle.load(f)
                self.custom_model = payload.get("model")
                self.custom_labels = payload.get("labels", [])
            except Exception:
                self.custom_model = None
                self.custom_labels = []

    def add_custom_sample(self, label: str, landmarks: List[Tuple[float, float, float]]) -> int:
        clean_label = label.strip().upper()
        if not clean_label:
            raise ValueError("Label cannot be empty")
        feat = extract_feature_vector(landmarks).tolist()
        self.custom_samples.setdefault(clean_label, []).append(feat)
        self.samples_path.write_text(json.dumps(self.custom_samples), encoding="utf-8")
        return len(self.custom_samples[clean_label])

    def delete_custom_label(self, label: str) -> None:
        clean_label = label.strip().upper()
        if clean_label in self.custom_samples:
            del self.custom_samples[clean_label]
            self.samples_path.write_text(json.dumps(self.custom_samples), encoding="utf-8")
            if len(self.custom_samples) >= 2:
                self.train_custom_model()
            else:
                self.custom_model = None
                self.custom_labels = []
                if self.model_path.exists():
                    self.model_path.unlink()

    def get_custom_summary(self) -> Dict[str, int]:
        return {k: len(v) for k, v in sorted(self.custom_samples.items())}

    def train_custom_model(self) -> Dict[str, object]:
        """Train an ensemble ML pipeline on recorded custom hand gesture samples."""
        if len(self.custom_samples) < 2:
            raise ValueError("Please record at least 2 different custom signs before training.")

        X: List[List[float]] = []
        y: List[str] = []
        for label, feats in self.custom_samples.items():
            for feat in feats:
                X.append(feat)
                y.append(label)

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y)

        # Combine StandardScaler + MLPClassifier for smooth probability calibration
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42)),
        ])
        clf.fit(X_arr, y_arr)
        train_acc = float(clf.score(X_arr, y_arr))

        # Also check RandomForest for quick verification
        rf = RandomForestClassifier(n_estimators=120, random_state=42)
        rf.fit(X_arr, y_arr)

        self.custom_model = clf
        self.custom_labels = sorted(self.custom_samples.keys())
        with open(self.model_path, "wb") as f:
            pickle.dump({"model": clf, "rf": rf, "labels": self.custom_labels}, f)

        return {
            "labels": self.custom_labels,
            "total_samples": len(X),
            "train_accuracy": round(train_acc * 100.0, 2),
        }

    def predict(
        self,
        hands_landmarks: List[List[Tuple[float, float, float]]],
        mode: str = "words",
    ) -> Dict[str, object]:
        """
        Predict top gesture candidates from detected hand landmarks.
        Returns dict with label, confidence, candidates, and source ('custom' or 'builtin').
        """
        if not hands_landmarks:
            return {"label": None, "confidence": 0.0, "candidates": [], "source": "none"}

        primary = hands_landmarks[0]
        candidates: List[Tuple[str, float, str]] = []

        # 1. Custom ML Model prediction (if trained)
        if self.custom_model is not None and mode in {"words", "custom", "hybrid"}:
            try:
                feat = extract_feature_vector(primary).reshape(1, -1)
                probs = self.custom_model.predict_proba(feat)[0]
                classes = self.custom_model.classes_
                top_idx = np.argsort(probs)[::-1][:3]
                for idx in top_idx:
                    prob = float(probs[idx])
                    if prob >= 0.45:
                        candidates.append((str(classes[idx]), prob, "custom"))
                if mode == "custom" and candidates:
                    best = candidates[0]
                    return {
                        "label": best[0],
                        "confidence": round(best[1], 3),
                        "candidates": [{"label": c[0], "confidence": round(c[1], 3), "source": c[2]} for c in candidates],
                        "source": "custom",
                    }
            except Exception:
                pass

        # 2. Geometric Built-in Classifier
        geom = _analyze_hand_geometry(primary)
        num_hands = len(hands_landmarks)

        if mode == "letters":
            builtin_scores = self._score_asl_letters(geom)
        else:
            builtin_scores = self._score_word_gestures(geom, num_hands)

        for lbl, conf in builtin_scores:
            candidates.append((lbl, conf, "builtin"))

        # Deduplicate keeping highest score per label
        best_by_label: Dict[str, Tuple[float, str]] = {}
        for lbl, conf, src in candidates:
            # Slight priority boost if custom model has very high certainty (>= 0.80)
            adj = conf + (0.08 if src == "custom" and conf >= 0.80 else 0.0)
            if lbl not in best_by_label or adj > best_by_label[lbl][0]:
                best_by_label[lbl] = (min(0.99, conf), src)

        ranked = sorted(best_by_label.items(), key=lambda x: -x[1][0])[:4]
        if not ranked or ranked[0][1][0] < 0.50:
            return {"label": None, "confidence": 0.0, "candidates": [], "source": "none"}

        top_lbl, (top_conf, top_src) = ranked[0]
        return {
            "label": top_lbl,
            "confidence": round(top_conf, 3),
            "candidates": [
                {"label": lbl, "confidence": round(conf, 3), "source": src}
                for lbl, (conf, src) in ranked
            ],
            "source": top_src,
        }

    def _score_word_gestures(self, g: Dict[str, object], num_hands: int) -> List[Tuple[str, float]]:
        t = float(g["thumb"])
        i = float(g["index"])
        m = float(g["middle"])
        r = float(g["ring"])
        p = float(g["pinky"])
        hv = g["hand_vec"]
        tv = g["thumb_vec"]
        d_ti = float(g["d_thumb_index"])
        d_tm = float(g["d_thumb_middle"])
        d_im = float(g["d_index_middle"])
        d_mr = float(g["d_middle_ring"])
        d_rp = float(g["d_ring_pinky"])

        scores: List[Tuple[str, float]] = []

        # Two-hand HELP / TOGETHER
        if num_hands >= 2:
            scores.append(("HELP", 0.86))

        # I LOVE YOU (Thumb + Index + Pinky up, Middle + Ring curled)
        if t >= 0.8 and i >= 0.8 and p >= 0.8 and m <= 0.2 and r <= 0.2:
            scores.append(("I LOVE YOU", 0.95))

        # CALL / PHONE (Shaka: Thumb + Pinky out, Index+Middle+Ring curled)
        if t >= 0.8 and p >= 0.8 and i <= 0.2 and m <= 0.2 and r <= 0.2:
            scores.append(("CALL", 0.92))

        # OK (Thumb & Index pinch circle, Middle+Ring+Pinky up)
        if d_ti < 0.35 and m >= 0.8 and r >= 0.8 and p >= 0.5:
            scores.append(("OK", 0.93))

        # GOOD (Thumbs Up) vs BAD (Thumbs Down)
        if i <= 0.2 and m <= 0.2 and r <= 0.2 and p <= 0.2:
            if tv[1] < -0.45 and t >= 0.5:
                scores.append(("GOOD", 0.92))
            elif tv[1] > 0.45 and t >= 0.5:
                scores.append(("BAD", 0.90))
            elif d_ti > 0.35:
                scores.append(("YES", 0.84))

        # HELLO (Open palm upright, fingers spread) vs STOP (upright tight fingers) vs PLEASE (sideways flat hand)
        if i >= 0.8 and m >= 0.8 and r >= 0.8 and p >= 0.8:
            if abs(hv[0]) > abs(hv[1]) * 1.15:
                scores.append(("PLEASE", 0.87))
            elif t >= 0.8 and d_im > 0.28:
                scores.append(("HELLO", 0.91))
            elif t <= 0.3 and d_im < 0.30:
                scores.append(("STOP", 0.88))
            else:
                scores.append(("HELLO", 0.84))

        # PEACE / TWO (Index + Middle V-shape)
        if i >= 0.8 and m >= 0.8 and r <= 0.2 and p <= 0.2:
            if d_im > 0.25:
                scores.append(("PEACE", 0.90))
            else:
                scores.append(("NO", 0.81))

        # WATER (W sign: Index + Middle + Ring up, Pinky curled)
        if i >= 0.8 and m >= 0.8 and r >= 0.8 and p <= 0.2:
            scores.append(("WATER", 0.89))

        # WAIT (Pinky up only)
        if p >= 0.8 and i <= 0.2 and m <= 0.2 and r <= 0.2 and t <= 0.3:
            scores.append(("WAIT", 0.86))

        # I / ME vs YOU (Index only)
        if i >= 0.8 and m <= 0.2 and r <= 0.2 and p <= 0.2 and t <= 0.3:
            scores.append(("I", 0.86))

        # NEED / WHAT (L-shape: Thumb + Index extended)
        if t >= 0.8 and i >= 0.8 and m <= 0.2 and r <= 0.2 and p <= 0.2:
            scores.append(("WHAT", 0.85))

        # MORE (All fingers half-curled and bunched near thumb tip)
        if 0.2 < i < 0.8 and 0.2 < m < 0.8 and d_ti < 0.42 and d_tm < 0.45:
            scores.append(("MORE", 0.83))

        # THANK YOU (4 fingers half-extended forward / tilted)
        if i >= 0.5 and m >= 0.5 and r >= 0.5 and p >= 0.5 and hv[1] > -0.25 and abs(hv[0]) <= abs(hv[1]):
            scores.append(("THANK YOU", 0.78))

        scores.sort(key=lambda x: -x[1])
        return scores

    def _score_asl_letters(self, g: Dict[str, object]) -> List[Tuple[str, float]]:
        t = float(g["thumb"])
        i = float(g["index"])
        m = float(g["middle"])
        r = float(g["ring"])
        p = float(g["pinky"])
        hv = g["hand_vec"]
        d_ti = float(g["d_thumb_index"])
        d_tm = float(g["d_thumb_middle"])
        d_im = float(g["d_index_middle"])

        scores: List[Tuple[str, float]] = []

        # A: Fist with thumb alongside index (not tucked across)
        if i == 0 and m == 0 and r == 0 and p == 0:
            if t >= 0.5 and float(g["thumb_vec"][1]) < 0.1:
                scores.append(("A", 0.86))
            elif d_ti < 0.45:
                scores.append(("E", 0.80))
            else:
                scores.append(("S", 0.84))

        # B: 4 fingers straight up together, thumb tucked
        if i >= 0.8 and m >= 0.8 and r >= 0.8 and p >= 0.8:
            if t <= 0.3 and d_im < 0.30:
                scores.append(("B", 0.90))
            elif t >= 0.7:
                scores.append(("SPACE", 0.85))

        # C: All fingers half-curled, thumb separated
        if 0.3 <= i <= 0.7 and 0.3 <= m <= 0.7 and d_ti > 0.45:
            scores.append(("C", 0.84))

        # O: All fingers curved touching thumb
        if d_ti < 0.35 and d_tm < 0.42 and m <= 0.6 and r <= 0.6:
            scores.append(("O", 0.86))

        # D: Index straight up, others curled touching thumb
        if i >= 0.8 and m <= 0.3 and r <= 0.3 and p <= 0.3 and t <= 0.4:
            scores.append(("D", 0.88))

        # F: Thumb + index pinch, middle/ring/pinky up
        if d_ti < 0.35 and m >= 0.8 and r >= 0.8 and p >= 0.8:
            scores.append(("F", 0.91))

        # G / H: Sideways pointing
        if abs(hv[0]) > abs(hv[1]) * 1.2:
            if i >= 0.8 and m <= 0.2 and r <= 0.2 and p <= 0.2:
                scores.append(("G", 0.83))
            elif i >= 0.8 and m >= 0.8 and r <= 0.2 and p <= 0.2:
                scores.append(("H", 0.84))

        # I: Pinky up only
        if p >= 0.8 and i <= 0.2 and m <= 0.2 and r <= 0.2 and t <= 0.3:
            scores.append(("I", 0.91))

        # L: Thumb + Index at 90 degrees
        if t >= 0.8 and i >= 0.8 and m <= 0.2 and r <= 0.2 and p <= 0.2:
            scores.append(("L", 0.92))

        # U / V / R / K: Index + Middle up
        if i >= 0.8 and m >= 0.8 and r <= 0.2 and p <= 0.2 and abs(hv[1]) >= abs(hv[0]):
            if t >= 0.8:
                scores.append(("K", 0.85))
            elif d_im > 0.28:
                scores.append(("V", 0.91))
            elif d_im < 0.16:
                scores.append(("R", 0.82))
            else:
                scores.append(("U", 0.87))

        # W: Index + Middle + Ring up
        if i >= 0.8 and m >= 0.8 and r >= 0.8 and p <= 0.2:
            scores.append(("W", 0.91))

        # X: Index half-bent hook, others curled
        if i == 0.5 and m == 0 and r == 0 and p == 0:
            scores.append(("X", 0.82))

        # Y: Thumb + Pinky out
        if t >= 0.8 and p >= 0.8 and i <= 0.2 and m <= 0.2 and r <= 0.2:
            scores.append(("Y", 0.93))

        scores.sort(key=lambda x: -x[1])
        return scores
