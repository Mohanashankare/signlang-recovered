"""
app.py
------
Flask application entry point for the Real-Time Sign Language Translator.

Routes:
    GET  /                 -> Home page
    GET  /upload           -> Upload-video page
    GET  /webcam           -> Live webcam page
    GET  /result           -> Last result page (server-rendered fallback)
    POST /api/predict/video   -> Accepts an uploaded video, runs the full
                                  pipeline, returns JSON prediction + audio
    POST /api/predict/frame   -> Accepts a single base64 webcam frame,
                                  returns landmark/annotated-frame + a
                                  running buffer prediction once enough
                                  frames have been collected
    POST /api/webcam/finalize -> Finalizes a webcam session's buffered
                                  frames into a prediction (mirrors the
                                  video pipeline)
    GET  /api/health        -> Simple health check
"""

import base64
import os
import time
import uuid

import cv2
import numpy as np
from flask import Flask, jsonify, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from utils.audio import text_to_speech
from utils.hand_tracking import HandTracker

from utils.preprocessing import prepare_model_input
from utils.prediction import predict_from_sequence
from utils.video_processing import (
    SEQUENCE_LENGTH,
    extract_landmark_sequence_from_video,
    process_webcam_frame,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
AUDIO_FOLDER = os.path.join(BASE_DIR, "static", "audio")
ALLOWED_VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100 MB

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(AUDIO_FOLDER, exist_ok=True)

# In-memory per-session webcam frame buffers: {session_id: [vector, vector, ...]}
# NOTE: for a production deployment with multiple workers, replace this with
# Redis or another shared store. Fine for a single-process local demo.
_webcam_buffers = {}
_webcam_trackers = {}


def allowed_video(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS


# --------------------------------------------------------------------------
# Page routes
# --------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload")
def upload_page():
    return render_template("upload.html")


@app.route("/webcam")
def webcam_page():
    return render_template("webcam.html")


@app.route("/result")
def result_page():
    return render_template("result.html")


# --------------------------------------------------------------------------
# API: video upload prediction
# --------------------------------------------------------------------------

@app.route("/api/predict/video", methods=["POST"])
def predict_video():
    start_time = time.perf_counter()

    if "video" not in request.files:
        return jsonify({"success": False, "error": "No video file was provided."}), 400

    file = request.files["video"]
    if file.filename == "":
        return jsonify({"success": False, "error": "No file selected."}), 400

    if not allowed_video(file.filename):
        return jsonify({
            "success": False,
            "error": f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}",
        }), 400

    filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        sequence, _ = extract_landmark_sequence_from_video(filepath, SEQUENCE_LENGTH)
        model_input = prepare_model_input(sequence)
        label, confidence, _inference_time = predict_from_sequence(model_input)
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 422
    except Exception as exc:  # noqa: BLE001
        return jsonify({"success": False, "error": f"Processing failed: {exc}"}), 500

    # Text-to-speech is treated as a "best effort" step: if the TTS engines
    # are unavailable (no internet for gTTS, no eSpeak for pyttsx3), we
    # still return the recognized text/confidence rather than failing the
    # whole request.
    audio_url = None
    try:
        audio_rel_path = text_to_speech(label)
        audio_url = url_for("static", filename=audio_rel_path)
    except Exception as exc:  # noqa: BLE001
        print(f"[predict_video] Text-to-speech unavailable: {exc}")

    total_time = time.perf_counter() - start_time

    return jsonify({
        "success": True,
        "text": label,
        "confidence": round(float(confidence) * 100, 2),
        "processing_time": round(total_time, 3),
        "audio_url": audio_url,
        "audio_warning": None if audio_url else "Speech audio could not be generated on this server (no internet access for gTTS and no local speech engine for pyttsx3).",
        "video_url": url_for("static", filename=f"uploads/{filename}"),
    })


# --------------------------------------------------------------------------
# API: live webcam prediction (frame-by-frame buffering)
# --------------------------------------------------------------------------

@app.route("/api/webcam/start", methods=["POST"])
def webcam_start():
    """Allocate a fresh session id + landmark buffer + hand tracker."""
    session_id = uuid.uuid4().hex
    _webcam_buffers[session_id] = []
    _webcam_trackers[session_id] = HandTracker()
    return jsonify({"success": True, "session_id": session_id})


@app.route("/api/predict/frame", methods=["POST"])
def predict_frame():
    """
    Accepts one base64-encoded JPEG frame from the browser's webcam feed,
    extracts hand landmarks, appends to the session buffer, and returns an
    annotated frame (with hand skeleton drawn) for live visual feedback.
    """
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id")
    frame_b64 = data.get("frame")

    if not session_id or session_id not in _webcam_buffers:
        return jsonify({"success": False, "error": "Invalid or expired session_id."}), 400
    if not frame_b64:
        return jsonify({"success": False, "error": "No frame data provided."}), 400

    try:
        img_bytes = base64.b64decode(frame_b64.split(",")[-1])
        np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode frame image.")
    except Exception as exc:  # noqa: BLE001
        return jsonify({"success": False, "error": f"Bad frame data: {exc}"}), 400

    tracker = _webcam_trackers[session_id]
    vector, annotated_frame, hand_detected = process_webcam_frame(frame, tracker)

    _webcam_buffers[session_id].append(vector)
    # Keep only the most recent SEQUENCE_LENGTH frames (sliding window).
    _webcam_buffers[session_id] = _webcam_buffers[session_id][-SEQUENCE_LENGTH:]

    _, buffer_img = cv2.imencode(".jpg", annotated_frame)
    annotated_b64 = base64.b64encode(buffer_img).decode("utf-8")

    return jsonify({
        "success": True,
        "hand_detected": hand_detected,
        "frames_buffered": len(_webcam_buffers[session_id]),
        "frames_needed": SEQUENCE_LENGTH,
        "annotated_frame": f"data:image/jpeg;base64,{annotated_b64}",
    })


@app.route("/api/webcam/finalize", methods=["POST"])
def webcam_finalize():
    """
    Runs the LSTM prediction on whatever frames have been buffered for this
    webcam session, generates speech, and cleans up the session.
    """
    start_time = time.perf_counter()
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id")

    if not session_id or session_id not in _webcam_buffers:
        return jsonify({"success": False, "error": "Invalid or expired session_id."}), 400

    buffered = _webcam_buffers.get(session_id, [])
    if len(buffered) == 0:
        return jsonify({"success": False, "error": "No frames captured yet. Show your hands to the camera."}), 422

    try:
        sequence = np.array(buffered, dtype=np.float32)
        model_input = prepare_model_input(sequence)
        label, confidence, _inference_time = predict_from_sequence(model_input)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"success": False, "error": f"Processing failed: {exc}"}), 500
    finally:
        # Clean up session resources regardless of success/failure.
        tracker = _webcam_trackers.pop(session_id, None)
        if tracker is not None:
            tracker.close()
        _webcam_buffers.pop(session_id, None)

    # Best-effort TTS, same rationale as the video-upload route.
    audio_url = None
    try:
        audio_rel_path = text_to_speech(label)
        audio_url = url_for("static", filename=audio_rel_path)
    except Exception as exc:  # noqa: BLE001
        print(f"[webcam_finalize] Text-to-speech unavailable: {exc}")

    total_time = time.perf_counter() - start_time

    return jsonify({
        "success": True,
        "text": label,
        "confidence": round(float(confidence) * 100, 2),
        "processing_time": round(total_time, 3),
        "audio_url": audio_url,
        "audio_warning": None if audio_url else "Speech audio could not be generated on this server (no internet access for gTTS and no local speech engine for pyttsx3).",
    })


# --------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------

@app.route("/api/health")
def health():
    from utils.prediction import get_predictor
    predictor = get_predictor()
    return jsonify({
        "status": "ok",
        "model_loaded": not predictor.demo_mode,
        "mode": "trained-model" if not predictor.demo_mode else "demo-mode",
        "num_labels": len(predictor.labels),
    })


@app.errorhandler(413)
def file_too_large(_exc):
    return jsonify({"success": False, "error": "File too large. Maximum upload size is 100 MB."}), 413


@app.errorhandler(404)
def not_found(_exc):
    return render_template("index.html"), 404


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
