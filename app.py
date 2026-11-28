"""
SignFlow AI — FastAPI Server for Real-Time Sign Language Detection,
Word Recognition, Custom ML Gesture Training, and Sentence Prediction.
"""

from __future__ import annotations

import asyncio
import base64
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from nlp import SentencePredictor
from vision.gesture_classifier import GestureClassifier
from vision.hand_tracker import HandTracker

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

app = FastAPI(title="SignFlow AI — Sign Language Detection & Sentence Prediction")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

predictor = SentencePredictor()
classifier = GestureClassifier(data_dir=DATA_DIR)
_tracker_lock = threading.Lock()
_hand_tracker: Optional[HandTracker] = None

# Shared latest hand landmarks from active camera stream for Custom Sign Recording
_latest_state: Dict[str, object] = {
    "landmarks": None,
    "timestamp": 0.0,
}



def get_tracker() -> HandTracker:
    global _hand_tracker
    with _tracker_lock:
        if _hand_tracker is None:
            _hand_tracker = HandTracker(models_dir=MODELS_DIR, max_hands=2)
        return _hand_tracker


class DwellTracker:
    """
    Smooths frame-by-frame predictions and locks a sign word/letter only after
    it is held steadily for `dwell_seconds` with a brief cooldown afterward.
    """

    def __init__(self, dwell_seconds: float = 0.8, cooldown_seconds: float = 1.0) -> None:
        self.dwell_seconds = dwell_seconds
        self.cooldown_seconds = cooldown_seconds
        self.candidate_label: Optional[str] = None
        self.candidate_start: float = 0.0
        self.last_locked_label: Optional[str] = None
        self.last_locked_time: float = 0.0

    def update(self, label: Optional[str], confidence: float) -> Tuple[float, Optional[str]]:
        now = time.monotonic()
        if not label or confidence < 0.55:
            self.candidate_label = None
            self.candidate_start = 0.0
            return 0.0, None

        # Prevent rapid accidental double-triggers of the same sign
        if label == self.last_locked_label and (now - self.last_locked_time) < self.cooldown_seconds:
            return 0.0, None

        if label != self.candidate_label:
            self.candidate_label = label
            self.candidate_start = now
            return 0.05, None

        elapsed = now - self.candidate_start
        progress = min(1.0, elapsed / max(0.25, self.dwell_seconds))
        if progress >= 1.0:
            self.last_locked_label = label
            self.last_locked_time = now
            self.candidate_label = None
            self.candidate_start = 0.0
            return 1.0, label
        return progress, None


def encode_frame_b64(bgr_frame: np.ndarray, quality: int = 76) -> str:
    ok, buf = cv2.imencode(".jpg", bgr_frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def process_bgr_frame(
    frame: np.ndarray,
    mode: str,
    mirror: bool,
    dwell: DwellTracker,
) -> Dict[str, object]:
    if mirror:
        frame = cv2.flip(frame, 1)

    tracker = get_tracker()
    annotated, hands_landmarks = tracker.process(frame, draw=True)

    if hands_landmarks:
        _latest_state["landmarks"] = hands_landmarks[0]
        _latest_state["timestamp"] = time.monotonic()
    else:
        if time.monotonic() - float(_latest_state["timestamp"]) > 0.6:
            _latest_state["landmarks"] = None

    detection = classifier.predict(hands_landmarks, mode=mode)
    progress, locked_token = dwell.update(detection["label"], float(detection["confidence"]))

    return {
        "frame": encode_frame_b64(annotated),
        "detection": detection,
        "dwell_progress": round(progress, 3),
        "locked_token": locked_token,
    }


# ---------------------------------------------------------------------------
# HTTP Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


class PredictNLPRequest(BaseModel):
    tokens: List[str] = []
    prefix: str = ""


@app.post("/api/nlp/predict")
def nlp_predict(req: PredictNLPRequest) -> Dict[str, object]:
    autocomplete = predictor.autocomplete_prefix(req.prefix, context_words=req.tokens, limit=6) if req.prefix else []
    next_words = predictor.predict_next_words(req.tokens, limit=6)
    sentence = predictor.gloss_to_sentence(req.tokens)
    return {
        "autocomplete": autocomplete,
        "next_words": next_words,
        "sentence": sentence,
    }


class SpeakRequest(BaseModel):
    text: str


@app.post("/api/speak")
def speak_offline(req: SpeakRequest) -> Dict[str, str]:
    text = req.text.strip()
    if not text:
        return {"status": "empty"}

    def _run_tts() -> None:
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
            engine.say(text)
            engine.runAndWait()
        except Exception:
            pass

    threading.Thread(target=_run_tts, daemon=True).start()
    return {"status": "ok"}


@app.post("/api/predict_image")
async def predict_image(
    file: UploadFile = File(...),
    mode: str = Form("words"),
) -> Dict[str, object]:
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid or unsupported image file.")

    # Resize large images for clean preview
    h, w = frame.shape[:2]
    if max(h, w) > 960:
        scale = 960.0 / max(h, w)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

    tracker = get_tracker()
    annotated, hands_landmarks = tracker.process(frame, draw=True)
    detection = classifier.predict(hands_landmarks, mode=mode)
    return {
        "frame": encode_frame_b64(annotated, quality=85),
        "detection": detection,
    }


# ---------------------------------------------------------------------------
# Custom Sign Training Endpoints
# ---------------------------------------------------------------------------

class CaptureSampleRequest(BaseModel):
    label: str


@app.get("/api/train/summary")
def train_summary() -> Dict[str, object]:
    return {
        "samples": classifier.get_custom_summary(),
        "trained_labels": classifier.custom_labels,
    }


@app.post("/api/train/capture")
def train_capture(req: CaptureSampleRequest) -> Dict[str, object]:
    landmarks = _latest_state.get("landmarks")
    ts = float(_latest_state.get("timestamp") or 0.0)
    if landmarks is None or (time.monotonic() - ts) > 0.75:
        return {"captured": False, "reason": "No hand currently detected"}

    count = classifier.add_custom_sample(req.label, landmarks)
    return {"captured": True, "label": req.label.strip().upper(), "total_for_label": count}


@app.post("/api/train/fit")
def train_fit() -> Dict[str, object]:
    try:
        return classifier.train_custom_model()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/train/class/{label}")
def train_delete(label: str) -> Dict[str, str]:
    classifier.delete_custom_label(label)
    return {"status": "deleted"}


# ---------------------------------------------------------------------------
# WebSocket Streams
# ---------------------------------------------------------------------------

@app.websocket("/ws/stream")
async def ws_local_camera(websocket: WebSocket) -> None:
    await websocket.accept()
    mode = websocket.query_params.get("mode", "words")
    mirror = websocket.query_params.get("mirror", "true").lower() == "true"
    dwell_secs = float(websocket.query_params.get("dwell", "0.8"))
    dwell = DwellTracker(dwell_seconds=dwell_secs)

    # Try DirectShow first on Windows for fast camera startup
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        await websocket.send_json({"error": "No local webcam detected. Try 'Browser Cam' or 'Upload Image'."})
        await websocket.close()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    config_state = {"mode": mode, "mirror": mirror}

    async def listen_config() -> None:
        try:
            while True:
                msg = await websocket.receive_json()
                if msg.get("type") == "config":
                    config_state["mode"] = msg.get("mode", config_state["mode"])
                    config_state["mirror"] = bool(msg.get("mirror", config_state["mirror"]))
                    dwell.dwell_seconds = float(msg.get("dwell", dwell.dwell_seconds))
        except Exception:
            pass

    listener = asyncio.create_task(listen_config())
    last_t = time.perf_counter()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                await asyncio.sleep(0.03)
                continue

            payload = process_bgr_frame(
                frame,
                mode=config_state["mode"],
                mirror=config_state["mirror"],
                dwell=dwell,
            )
            now_t = time.perf_counter()
            dt = max(1e-4, now_t - last_t)
            last_t = now_t
            fps = fps * 0.8 + (1.0 / dt) * 0.2
            payload["fps"] = round(fps, 1)

            await websocket.send_json(payload)
            await asyncio.sleep(0.01)
    except WebSocketDisconnect:
        pass
    finally:
        listener.cancel()
        cap.release()


@app.websocket("/ws/browser")
async def ws_browser_camera(websocket: WebSocket) -> None:
    await websocket.accept()
    mode = "words"
    mirror = True
    dwell = DwellTracker(dwell_seconds=0.8)
    last_t = time.perf_counter()
    fps = 0.0

    try:
        while True:
            msg = await websocket.receive_json()
            if msg.get("type") == "config":
                mode = msg.get("mode", mode)
                mirror = bool(msg.get("mirror", mirror))
                dwell.dwell_seconds = float(msg.get("dwell", dwell.dwell_seconds))
                continue

            if msg.get("type") == "frame":
                data_url = msg.get("image", "")
                if "," not in data_url:
                    continue
                b64_part = data_url.split(",", 1)[1]
                raw = base64.b64decode(b64_part)
                arr = np.frombuffer(raw, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                payload = process_bgr_frame(frame, mode=mode, mirror=mirror, dwell=dwell)
                now_t = time.perf_counter()
                dt = max(1e-4, now_t - last_t)
                last_t = now_t
                fps = fps * 0.8 + (1.0 / dt) * 0.2
                payload["fps"] = round(fps, 1)
                await websocket.send_json(payload)
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    print("\n============================================================")
    print("  SignFlow AI - Sign Language Detection & Sentence Studio")
    print("  Open in your browser: http://127.0.0.1:8000")
    print("============================================================\n")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
