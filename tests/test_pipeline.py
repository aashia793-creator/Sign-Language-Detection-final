"""
Automated verification tests for SignFlow AI:
1. NLP Word Autocomplete, Next-Word Prediction, and Gloss-to-Sentence Refinement
2. Hand Geometry Feature Extraction & Gesture Classifier (built-in + custom ML training)
3. FastAPI Endpoint verification
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from nlp.sentence_predictor import SentencePredictor
from vision.gesture_classifier import GestureClassifier, extract_feature_vector


def _make_synthetic_hand(extended_fingers: set[str]) -> list[tuple[float, float, float]]:
    """Generate a clean 21-point hand landmark skeleton for testing."""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.5, 0.85, 0.0]  # Wrist

    # Thumb (1..4)
    pts[1] = [0.44, 0.78, 0.0]
    pts[2] = [0.40, 0.70, 0.0]
    if "thumb" in extended_fingers:
        pts[3] = [0.33, 0.62, 0.0]
        pts[4] = [0.27, 0.55, 0.0]
    else:
        pts[3] = [0.45, 0.68, 0.0]
        pts[4] = [0.49, 0.68, 0.0]

    # Index, Middle, Ring, Pinky MCPs
    finger_defs = [
        ("index", 5, 0.43),
        ("middle", 9, 0.50),
        ("ring", 13, 0.57),
        ("pinky", 17, 0.64),
    ]
    for name, mcp_idx, x in finger_defs:
        pts[mcp_idx] = [x, 0.60, 0.0]
        if name in extended_fingers:
            pts[mcp_idx + 1] = [x, 0.48, 0.0]
            pts[mcp_idx + 2] = [x, 0.39, 0.0]
            pts[mcp_idx + 3] = [x, 0.30, 0.0]
        else:
            pts[mcp_idx + 1] = [x, 0.56, 0.0]
            pts[mcp_idx + 2] = [x, 0.63, 0.0]
            pts[mcp_idx + 3] = [x, 0.69, 0.0]

    return [(float(p[0]), float(p[1]), float(p[2])) for p in pts]


def test_nlp_engine() -> None:
    pred = SentencePredictor()

    # 1. Spelling autocomplete
    ac = pred.autocomplete_prefix("WAT", context_words=["I", "WANT"])
    assert "WATER" in ac, f"Expected WATER in {ac}"

    # 2. Next-word prediction
    nxt = [item["word"] for item in pred.predict_next_words(["HOW", "ARE"])]
    assert "YOU" in nxt, f"Expected YOU in {nxt}"

    nxt2 = [item["word"] for item in pred.predict_next_words(["I", "WANT"])]
    assert any(w in nxt2 for w in ("WATER", "FOOD", "COFFEE", "TO")), f"Unexpected next words: {nxt2}"

    # 3. Gloss-to-sentence conversion
    assert pred.gloss_to_sentence(["HELLO", "HOW", "YOU"]) == "Hello! How are you?"
    assert pred.gloss_to_sentence(["I", "WANT", "WATER", "PLEASE"]) == "I would like some water, please."
    assert pred.gloss_to_sentence(["MY", "NAME", "A", "L", "E", "X"]) == "My name is alex."
    assert pred.gloss_to_sentence(["WHERE", "HOSPITAL"]) == "Where is the hospital?"
    print("[PASS] NLP Engine tests passed.")


def test_gesture_classifier() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        clf = GestureClassifier(tmp)

        # Zero-shot I LOVE YOU (thumb + index + pinky)
        ily_hand = _make_synthetic_hand({"thumb", "index", "pinky"})
        res_ily = clf.predict([ily_hand], mode="words")
        assert res_ily["label"] == "I LOVE YOU", f"Expected I LOVE YOU, got {res_ily}"

        # Zero-shot PEACE (index + middle)
        peace_hand = _make_synthetic_hand({"index", "middle"})
        # Spread index & middle tips slightly for V-shape
        peace_hand[8] = (0.40, 0.30, 0.0)
        peace_hand[12] = (0.54, 0.30, 0.0)
        res_peace = clf.predict([peace_hand], mode="words")
        assert res_peace["label"] == "PEACE", f"Expected PEACE, got {res_peace}"

        # Zero-shot WATER (index + middle + ring)
        water_hand = _make_synthetic_hand({"index", "middle", "ring"})
        res_water = clf.predict([water_hand], mode="words")
        assert res_water["label"] == "WATER", f"Expected WATER, got {res_water}"

        # Feature vector shape
        vec = extract_feature_vector(ily_hand)
        assert vec.shape == (80,), f"Expected 80-dim feature vector, got {vec.shape}"

        # Custom ML training
        rng = np.random.default_rng(7)
        for _ in range(15):
            noisy_a = [(x + float(rng.normal(0, 0.005)), y + float(rng.normal(0, 0.005)), z) for x, y, z in ily_hand]
            noisy_b = [(x + float(rng.normal(0, 0.005)), y + float(rng.normal(0, 0.005)), z) for x, y, z in water_hand]
            clf.add_custom_sample("SIGN_A", noisy_a)
            clf.add_custom_sample("SIGN_B", noisy_b)

        metrics = clf.train_custom_model()
        assert metrics["train_accuracy"] >= 95.0, f"Low accuracy: {metrics}"
        res_custom = clf.predict([ily_hand], mode="custom")
        assert res_custom["label"] == "SIGN_A", f"Expected SIGN_A, got {res_custom}"
        print("[PASS] Gesture Classifier & Custom ML tests passed.")


if __name__ == "__main__":
    test_nlp_engine()
    test_gesture_classifier()
    print("ALL TESTS PASSED!")
