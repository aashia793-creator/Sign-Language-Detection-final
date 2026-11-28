"""
SignFlow AI — Streamlit Frontend for Sign Language Detection & Sentence Prediction.
Run in VS Code terminal:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from nlp.sentence_predictor import NOTEBOOK_98_WORDS, SentencePredictor
from vision.gesture_classifier import GestureClassifier
from vision.hand_tracker import HandTracker
from vision.lstm_predictor import LSTMSequencePredictor

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

SIGN_GUIDE = [
    ("HELLO", "Word Sign", "Open palm upright with all 5 fingers extended and spread."),
    ("I LOVE YOU", "Word Sign", "Thumb, index, and pinky extended; middle and ring fingers curled."),
    ("GOOD", "Word Sign", "Thumbs-up gesture pointing upward with 4 fingers curled."),
    ("BAD", "Word Sign", "Thumbs-down gesture pointing downward."),
    ("OK", "Word Sign", "Thumb and index fingertips pinched in a circle; other 3 fingers up."),
    ("YES", "Word Sign", "Closed fist held steady (ASL S/A posture)."),
    ("NO", "Word Sign", "Index and middle fingers together upright; ring and pinky curled."),
    ("PEACE", "Word Sign", "Index and middle fingers spread apart in a V-shape."),
    ("WATER", "Word Sign", "Index, middle, and ring fingers extended in a W-shape."),
    ("STOP", "Word Sign", "Flat upright palm with 4 fingers pressed together, thumb tucked."),
    ("PLEASE", "Word Sign", "Flat hand held horizontally."),
    ("CALL", "Word Sign", "Shaka sign: thumb and pinky extended outward."),
    ("WHAT", "Word Sign", "L-shape: thumb and index finger extended at 90 degrees."),
    ("I", "Word Sign", "Only index finger pointing upright."),
    ("WAIT", "Word Sign", "Only pinky finger extended upright."),
    ("HELP", "Two-Hand Sign", "Show both hands in camera view."),
]


@st.cache_resource
def load_engines() -> Tuple[HandTracker, GestureClassifier, SentencePredictor, LSTMSequencePredictor]:
    tracker = HandTracker(models_dir=MODELS_DIR, max_hands=2)
    classifier = GestureClassifier(data_dir=DATA_DIR)
    predictor = SentencePredictor()
    lstm = LSTMSequencePredictor(models_dir=MODELS_DIR)
    return tracker, classifier, predictor, lstm


def speak_text_async(text: str) -> None:
    clean = text.strip()
    if not clean:
        return

    def _run() -> None:
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
            engine.say(clean)
            engine.runAndWait()
        except Exception:
            pass

    threading.Thread(target=_run, daemon=True).start()


def init_session_state() -> None:
    defaults = {
        "tokens": [],
        "letter_buffer": [],
        "history": [],
        "webcam_running": False,
        "last_detection": {"label": None, "confidence": 0.0, "candidates": [], "source": "none"},
        "candidate_label": None,
        "candidate_start": 0.0,
        "last_locked_label": None,
        "last_locked_time": 0.0,
        "latest_landmarks": None,
        "last_frame_rgb": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def accept_token(token: str, mode: str, auto_speak: bool) -> None:
    clean = token.strip().upper()
    if not clean:
        return

    if clean == "SPACE":
        if st.session_state.letter_buffer:
            word = "".join(st.session_state.letter_buffer)
            st.session_state.letter_buffer = []
            st.session_state.tokens.append(word)
            if auto_speak:
                speak_text_async(word)
        return

    if clean == "BACKSPACE":
        if st.session_state.letter_buffer:
            st.session_state.letter_buffer.pop()
        elif st.session_state.tokens:
            st.session_state.tokens.pop()
        return

    if mode == "letters" and len(clean) == 1 and clean.isalpha():
        st.session_state.letter_buffer.append(clean)
    else:
        if st.session_state.letter_buffer:
            st.session_state.tokens.append("".join(st.session_state.letter_buffer))
            st.session_state.letter_buffer = []
        st.session_state.tokens.append(clean)
        if auto_speak:
            speak_text_async(clean)


def update_dwell_lock(
    label: Optional[str],
    confidence: float,
    dwell_seconds: float,
    mode: str,
    auto_speak: bool,
) -> Tuple[float, Optional[str]]:
    now = time.monotonic()
    if not label or confidence < 0.55:
        st.session_state.candidate_label = None
        st.session_state.candidate_start = 0.0
        return 0.0, None

    if (
        label == st.session_state.last_locked_label
        and (now - st.session_state.last_locked_time) < 1.1
    ):
        return 0.0, None

    if label != st.session_state.candidate_label:
        st.session_state.candidate_label = label
        st.session_state.candidate_start = now
        return 0.05, None

    elapsed = now - st.session_state.candidate_start
    progress = min(1.0, elapsed / max(0.25, dwell_seconds))
    if progress >= 1.0:
        st.session_state.last_locked_label = label
        st.session_state.last_locked_time = now
        st.session_state.candidate_label = None
        st.session_state.candidate_start = 0.0
        accept_token(label, mode=mode, auto_speak=auto_speak)
        return 1.0, label
    return progress, None


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }
        .hero-banner {
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.95), rgba(14, 116, 144, 0.35));
            border: 1px solid rgba(34, 211, 238, 0.3);
            border-radius: 16px;
            padding: 18px 24px;
            margin-bottom: 18px;
        }
        .hero-banner h1 {
            margin: 0;
            font-size: 1.8rem;
            color: #f8fafc;
        }
        .hero-banner p {
            margin: 4px 0 0 0;
            color: #94a3b8;
            font-size: 0.95rem;
        }
        .sentence-card {
            background: linear-gradient(180deg, rgba(15, 23, 42, 0.95), rgba(10, 25, 47, 0.96));
            border: 1px solid rgba(34, 211, 238, 0.45);
            border-radius: 14px;
            padding: 16px 20px;
            margin: 10px 0 14px 0;
        }
        .sentence-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #22d3ee;
            font-weight: 700;
            margin-bottom: 6px;
        }
        .sentence-text {
            font-size: 1.45rem;
            font-weight: 700;
            color: #ffffff;
            line-height: 1.4;
        }
        .gloss-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            padding: 10px 12px;
            border-radius: 12px;
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.22);
            min-height: 46px;
            align-items: center;
        }
        .gloss-pill {
            background: rgba(99, 102, 241, 0.25);
            border: 1px solid rgba(129, 140, 248, 0.5);
            color: #e0e7ff;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
        }
        .letter-pill {
            background: rgba(34, 211, 238, 0.2);
            border: 1px solid rgba(34, 211, 238, 0.5);
            color: #67e8f9;
            padding: 4px 10px;
            border-radius: 8px;
            font-family: monospace;
            font-weight: 700;
        }
        .guide-box {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 12px;
            padding: 12px 14px;
            height: 100%;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sentence_studio(
    tracker: HandTracker,
    classifier: GestureClassifier,
    predictor: SentencePredictor,
    lstm: LSTMSequencePredictor,
    mode: str,
    dwell_seconds: float,
    mirror: bool,
    auto_speak: bool,
) -> None:
    col_cam, col_nlp = st.columns([1.15, 1.0], gap="large")

    # ---------------- RIGHT COLUMN: WORD & SENTENCE PREDICTION ----------------
    with col_nlp:
        st.subheader("🧠 Word & Sentence Prediction")

        # 1. Fingerspelling buffer & autocomplete
        if mode == "letters" or st.session_state.letter_buffer:
            st.markdown("**🔤 Fingerspelling Buffer & Word Autocomplete**")
            if st.session_state.letter_buffer:
                pills_html = "".join(
                    f'<span class="letter-pill">{ch}</span>'
                    for ch in st.session_state.letter_buffer
                )
                st.markdown(f'<div class="gloss-strip">{pills_html}</div>', unsafe_allow_html=True)
            else:
                st.caption("Spell letters A–Z to see instant word autocomplete suggestions.")

            b_col1, b_col2 = st.columns(2)
            with b_col1:
                if st.button("✅ Commit Spelled Word", use_container_width=True):
                    accept_token("SPACE", mode="words", auto_speak=auto_speak)
                    st.rerun()
            with b_col2:
                if st.button("⌫ Backspace Letter", use_container_width=True):
                    if st.session_state.letter_buffer:
                        st.session_state.letter_buffer.pop()
                    st.rerun()

            prefix = "".join(st.session_state.letter_buffer)
            if prefix:
                ac_words = predictor.autocomplete_prefix(
                    prefix, context_words=st.session_state.tokens, limit=5
                )
                if ac_words:
                    st.caption("Autocomplete Suggestions:")
                    ac_cols = st.columns(len(ac_words))
                    for idx, word in enumerate(ac_words):
                        if ac_cols[idx].button(word, key=f"ac_{word}_{idx}", use_container_width=True):
                            st.session_state.letter_buffer = []
                            st.session_state.tokens.append(word)
                            if auto_speak:
                                speak_text_async(word)
                            st.rerun()

        # 2. Detected Sign Words (Gloss)
        st.markdown("**🧩 Detected Sign Words (Gloss Stream)**")
        if st.session_state.tokens:
            gloss_html = "".join(
                f'<span class="gloss-pill">{tok}</span>' for tok in st.session_state.tokens
            )
            st.markdown(f'<div class="gloss-strip">{gloss_html}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="gloss-strip"><span style="color:#64748b;">Recognized gestures will appear here as words...</span></div>',
                unsafe_allow_html=True,
            )

        c_undo, c_clear, c_space = st.columns(3)
        with c_undo:
            if st.button("↩ Undo Word", use_container_width=True):
                if st.session_state.tokens:
                    st.session_state.tokens.pop()
                st.rerun()
        with c_clear:
            if st.button("🗑 Clear All", use_container_width=True):
                st.session_state.tokens = []
                st.session_state.letter_buffer = []
                st.rerun()
        with c_space:
            def _on_quick_add() -> None:
                chosen = st.session_state.get("quick_add_word", "+ Add Word...")
                if chosen != "+ Add Word...":
                    accept_token(chosen, mode="words", auto_speak=auto_speak)
                    st.session_state["quick_add_word"] = "+ Add Word..."

            st.selectbox(
                "Quick Add Word",
                options=["+ Add Word..."] + NOTEBOOK_98_WORDS,
                key="quick_add_word",
                on_change=_on_quick_add,
                label_visibility="collapsed",
            )

        # 3. Context-Aware Next Word Predictions
        st.markdown("**✨ Predicted Next Words (Click to append)**")
        next_preds = predictor.predict_next_words(st.session_state.tokens, limit=6)
        if next_preds:
            row1 = st.columns(3)
            row2 = st.columns(3)
            all_cols = row1 + row2
            for idx, item in enumerate(next_preds):
                w = str(item["word"])
                conf_pct = int(round(float(item["confidence"]) * 100))
                if all_cols[idx].button(
                    f"{w} ({conf_pct}%)",
                    key=f"nxt_{idx}_{w}_{len(st.session_state.tokens)}",
                    use_container_width=True,
                ):
                    accept_token(w, mode="words", auto_speak=auto_speak)
                    st.rerun()

        # 4. Predicted Natural English Sentence
        natural_sentence = predictor.gloss_to_sentence(st.session_state.tokens)
        st.markdown(
            f"""
            <div class="sentence-card">
              <div class="sentence-label">💬 Predicted Natural Sentence (Gloss → English AI)</div>
              <div class="sentence-text">{natural_sentence or "Start signing or click predicted words to build a sentence..."}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        s1, s2, s3 = st.columns(3)
        with s1:
            if st.button("🔊 Speak Sentence", type="primary", use_container_width=True):
                if natural_sentence:
                    speak_text_async(natural_sentence)
                else:
                    st.warning("No sentence yet.")
        with s2:
            if st.button("💾 Save & New", use_container_width=True):
                if natural_sentence:
                    st.session_state.history.insert(
                        0,
                        {
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "gloss": " ".join(st.session_state.tokens),
                            "sentence": natural_sentence,
                        },
                    )
                    st.session_state.tokens = []
                    st.session_state.letter_buffer = []
                    st.rerun()
        with s3:
            export_lines = [
                f"[{h['time']}] ({h['gloss']}) -> {h['sentence']}"
                for h in st.session_state.history
            ]
            if natural_sentence:
                export_lines.insert(
                    0, f"[CURRENT] ({' '.join(st.session_state.tokens)}) -> {natural_sentence}"
                )
            st.download_button(
                "⬇ Export .TXT",
                data="\n".join(export_lines) if export_lines else "No transcript yet.",
                file_name="signflow_transcript.txt",
                mime="text/plain",
                use_container_width=True,
            )

        if st.session_state.history:
            with st.expander(f"📜 Saved Transcript ({len(st.session_state.history)})", expanded=False):
                for item in st.session_state.history:
                    st.markdown(f"**{item['sentence']}**  \n`{item['time']}` • Gloss: `{item['gloss']}`")

    # ---------------- LEFT COLUMN: WEBCAM / IMAGE VISION ----------------
    with col_cam:
        st.subheader("📷 Live Hand & Gesture Detection")

        cam_source = st.radio(
            "Input Source",
            ["Live Webcam (Real-Time)", "Snapshot / Upload Image"],
            horizontal=True,
        )

        if cam_source == "Snapshot / Upload Image":
            st.session_state.webcam_running = False
            tab_snap, tab_file = st.tabs(["📸 Browser Snapshot", "📁 Upload Image"])
            img_bgr: Optional[np.ndarray] = None

            with tab_snap:
                snap = st.camera_input("Take a photo of your hand sign")
                if snap is not None:
                    arr = np.frombuffer(snap.getvalue(), dtype=np.uint8)
                    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)

            with tab_file:
                up = st.file_uploader("Upload a hand gesture photo", type=["jpg", "jpeg", "png", "bmp"])
                if up is not None:
                    arr = np.frombuffer(up.getvalue(), dtype=np.uint8)
                    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)

            if img_bgr is not None:
                if mirror:
                    img_bgr = cv2.flip(img_bgr, 1)
                annotated, hands_lms, _ = tracker.process_with_handedness(img_bgr, draw=True)
                det = classifier.predict(hands_lms, mode="words" if mode == "lstm" else mode)
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
                if det["label"]:
                    st.success(f"Detected: **{det['label']}** ({int(det['confidence']*100)}% confidence)")
                    if st.button(f"➕ Add '{det['label']}' to Sentence", type="primary"):
                        accept_token(str(det["label"]), mode=mode, auto_speak=auto_speak)
                        st.rerun()
                else:
                    st.info("No hand gesture recognized clearly. Try holding your hand centered in frame.")
            return

        # Live OpenCV Webcam Controls
        b1, b2 = st.columns(2)
        with b1:
            if st.button("▶ Start Live Webcam", type="primary", use_container_width=True, disabled=st.session_state.webcam_running):
                st.session_state.webcam_running = True
                st.rerun()
        with b2:
            if st.button("■ Stop Webcam", use_container_width=True, disabled=not st.session_state.webcam_running):
                st.session_state.webcam_running = False
                st.rerun()

        frame_placeholder = st.empty()
        hud_placeholder = st.empty()
        progress_placeholder = st.empty()

        if not st.session_state.webcam_running:
            if st.session_state.last_frame_rgb is not None:
                frame_placeholder.image(st.session_state.last_frame_rgb, use_container_width=True)
            else:
                frame_placeholder.info("Click **Start Live Webcam** above to track hand gestures in real time.")
            return

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Could not open local webcam. Try **Snapshot / Upload Image** mode above.")
            st.session_state.webcam_running = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        try:
            while st.session_state.webcam_running:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.03)
                    continue

                if mirror:
                    frame = cv2.flip(frame, 1)

                annotated, hands_lms, handedness = tracker.process_with_handedness(frame, draw=True)
                if hands_lms:
                    st.session_state.latest_landmarks = hands_lms[0]

                if mode == "lstm" and lstm.available:
                    det = lstm.push_and_predict(hands_lms, handedness)
                else:
                    det = classifier.predict(hands_lms, mode="words" if mode == "lstm" else mode)

                label = det.get("label")
                conf = float(det.get("confidence", 0.0))

                # Draw sleek HUD banner directly on video frame
                overlay = annotated.copy()
                cv2.rectangle(overlay, (10, 10), (330, 74), (10, 16, 30), -1)
                cv2.addWeighted(overlay, 0.72, annotated, 0.28, 0, annotated)
                hud_text = f"{label} ({int(conf * 100)}%)" if label else "Show hand sign..."
                cv2.putText(
                    annotated,
                    hud_text,
                    (20, 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (34, 211, 238) if label else (180, 190, 210),
                    2,
                    cv2.LINE_AA,
                )

                progress, locked = update_dwell_lock(
                    label=label,
                    confidence=conf,
                    dwell_seconds=dwell_seconds,
                    mode=mode,
                    auto_speak=auto_speak,
                )

                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                st.session_state.last_frame_rgb = rgb
                frame_placeholder.image(rgb, channels="RGB", use_container_width=True)

                cands = " | ".join(
                    f"{c['label']} {int(c['confidence']*100)}%" for c in det.get("candidates", [])
                )
                hud_placeholder.markdown(
                    f"**Detected:** `{label or 'None'}` • **Confidence:** `{int(conf*100)}%` • **Top Matches:** {cands or '—'}"
                )
                progress_placeholder.progress(
                    progress,
                    text=f"Hold sign steady to lock word ({int(progress*100)}%)"
                    if label
                    else "Waiting for hand gesture...",
                )

                if locked:
                    st.toast(f"Locked word: {locked}", icon="✅")
                    st.rerun()

                time.sleep(0.025)
        finally:
            cap.release()


def render_custom_trainer(tracker: HandTracker, classifier: GestureClassifier) -> None:
    st.subheader("🎓 Train Your Own Sign Language Words")
    st.write(
        "Teach SignFlow AI any custom word or gesture! Enter a word below, hold your gesture in front of the webcam, "
        "record 25 samples, and train a neural MLP classifier in less than a second."
    )

    col_left, col_right = st.columns([1.2, 1.0], gap="large")
    with col_left:
        label = st.text_input("Custom Sign Word / Phrase", placeholder="e.g., COFFEE, EMERGENCY, THANK YOU")
        mirror_rec = st.checkbox("Mirror Camera Preview", value=True, key="trainer_mirror")

        if st.button("⏺ Capture 25 Samples from Webcam", type="primary"):
            clean_label = label.strip().upper()
            if not clean_label:
                st.error("Please enter a sign label first.")
            else:
                cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    st.error("Could not access local webcam.")
                else:
                    preview = st.empty()
                    pbar = st.progress(0, text=f"Capturing '{clean_label}'...")
                    captured = 0
                    try:
                        for _ in range(70):
                            if captured >= 25:
                                break
                            ok, frame = cap.read()
                            if not ok:
                                continue
                            if mirror_rec:
                                frame = cv2.flip(frame, 1)
                            annotated, hands_lms, _ = tracker.process_with_handedness(frame, draw=True)
                            preview.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
                            if hands_lms:
                                classifier.add_custom_sample(clean_label, hands_lms[0])
                                captured += 1
                                pbar.progress(captured / 25, text=f"Captured {captured}/25 samples for '{clean_label}'")
                            time.sleep(0.05)
                    finally:
                        cap.release()

                    if captured > 0:
                        st.success(f"Recorded {captured} samples for **{clean_label}**!")
                    else:
                        st.warning("No hand detected during capture. Please keep your hand visible.")

        if st.button("⚡ Train Custom ML Model", use_container_width=True):
            try:
                metrics = classifier.train_custom_model()
                st.success(
                    f"Trained on {metrics['total_samples']} samples across {len(metrics['labels'])} classes! "
                    f"Training Accuracy: **{metrics['train_accuracy']}%**"
                )
            except ValueError as exc:
                st.error(str(exc))

    with col_right:
        st.markdown("**📦 Recorded Custom Signs**")
        summary = classifier.get_custom_summary()
        if not summary:
            st.info("No custom signs recorded yet. Record at least 2 words to train.")
        else:
            for cls_name, count in summary.items():
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"**{cls_name}** — `{count} samples`")
                if c2.button("Delete", key=f"del_{cls_name}"):
                    classifier.delete_custom_label(cls_name)
                    st.rerun()


def render_dictionary() -> None:
    st.subheader("📖 Built-in Gestures & 98-Word Vocabulary")
    st.markdown("**Zero-Shot Hand Gestures (Ready Immediately)**")

    cols = st.columns(4)
    for idx, (word, kind, desc) in enumerate(SIGN_GUIDE):
        with cols[idx % 4]:
            st.markdown(
                f"""
                <div class="guide-box">
                  <div style="color:#818cf8;font-size:0.72rem;font-weight:700;">{kind.upper()}</div>
                  <div style="color:#22d3ee;font-size:1.05rem;font-weight:700;margin:2px 0 6px 0;">{word}</div>
                  <div style="color:#94a3b8;font-size:0.84rem;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.markdown(f"**📚 Integrated 98-Word Sign Vocabulary (`language.ipynb`)**")
    st.write(", ".join(f"`{w}`" for w in NOTEBOOK_98_WORDS))


def main() -> None:
    st.set_page_config(
        page_title="SignFlow AI — Sign Language Detection & Sentence Prediction",
        page_icon="🤟",
        layout="wide",
    )
    init_session_state()
    inject_custom_css()

    tracker, classifier, predictor, lstm = load_engines()

    st.markdown(
        """
        <div class="hero-banner">
          <h1>🤟 SignFlow AI — Sign Language Detection &amp; Sentence Prediction</h1>
          <p>Real-time hand gesture detection → word prediction → fluent natural English sentence generation</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("⚙ Studio Controls")
        mode_options = {
            "Word Signs (Zero-Shot + Custom)": "words",
            "Fingerspell (A–Z Letters)": "letters",
            "Custom Trained ML Only": "custom",
        }
        if lstm.available:
            mode_options["98-Word LSTM Model (.keras)"] = "lstm"

        selected_label = st.selectbox("Detection Mode", list(mode_options.keys()))
        mode = mode_options[selected_label]

        dwell_seconds = st.slider("Hold-to-Confirm Speed (sec)", 0.3, 1.6, 0.8, 0.1)
        mirror = st.checkbox("Mirror Webcam", value=True)
        auto_speak = st.checkbox("Auto-Speak Locked Words", value=False)

        st.divider()
        st.markdown("**📊 Model Status**")
        st.caption(f"• Hand Landmarker: `Ready`")
        st.caption(f"• Custom ML Classes: `{len(classifier.custom_labels)}`")
        st.caption(f"• 98-Word LSTM (`.keras`): `{'Loaded' if lstm.available else 'Optional (drop in models/)'}`")
        st.caption("• NLP Sentence Engine: `Active (98+ words)`")

    tab_live, tab_train, tab_guide = st.tabs(
        ["🎥 Live Detection & Sentence Studio", "🎓 Train Custom Signs", "📖 Sign Guide & 98 Words"]
    )

    with tab_live:
        render_sentence_studio(
            tracker=tracker,
            classifier=classifier,
            predictor=predictor,
            lstm=lstm,
            mode=mode,
            dwell_seconds=dwell_seconds,
            mirror=mirror,
            auto_speak=auto_speak,
        )

    with tab_train:
        render_custom_trainer(tracker=tracker, classifier=classifier)

    with tab_guide:
        render_dictionary()


if __name__ == "__main__":
    main()
