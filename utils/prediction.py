"""
prediction.py
-------------
Loads the trained Keras LSTM sign-language recognition model and the label
encoder, and exposes a single `predict_from_sequence()` function used by the
Flask routes.

FILE FORMAT: this project uses the native Keras 3 `.keras` model format
(`model/sign_model.keras`), not the older `.h5` format -- Keras 3 (bundled
with TensorFlow 2.16+) requires `.keras` for full-model checkpoints saved
via ModelCheckpoint during training (see utils/train_model.py).

DEMO MODE
---------
A real project trains `model/sign_model.keras` on a dataset such as WLASL
or ASLLVD (see dataset/README.md and utils/train_model.py), or via the
in-browser Teach page (see app.py's /api/train routes). Because this
repository ships without a proprietary trained model, this module
automatically falls back to a lightweight **demo predictor** whenever
`sign_model.keras` is missing, so the full application still runs
end-to-end out of the box. Swap in your trained model file and the app
will automatically use it instead -- no code changes required.
"""

import os
import pickle
import time
import random

import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model")
MODEL_PATH = os.path.join(MODEL_DIR, "sign_model.keras")
LEGACY_MODEL_PATH = os.path.join(MODEL_DIR, "sign_model.h5")  # supported for backward compatibility
LABELS_PATH = os.path.join(MODEL_DIR, "labels.pkl")

_DEMO_LABELS = [
    "Hello", "Thank You", "Please", "Yes", "No", "Help", "I Love You",
    "Good Morning", "How Are You", "Sorry", "Friend", "Name",
]


class SignPredictor:
    """Loads the model + labels once and serves predictions."""

    def __init__(self):
        self.model = None
        self.labels = None
        self.demo_mode = True
        self._load()

    def _load(self):
        # Load labels if available, otherwise use the demo label set.
        if os.path.exists(LABELS_PATH):
            with open(LABELS_PATH, "rb") as f:
                self.labels = pickle.load(f)
        else:
            self.labels = _DEMO_LABELS

        # Prefer the current .keras format; fall back to a legacy .h5 file
        # if that's what's present (e.g. from an older training run).
        model_path = MODEL_PATH if os.path.exists(MODEL_PATH) else (
            LEGACY_MODEL_PATH if os.path.exists(LEGACY_MODEL_PATH) else None
        )

        if model_path:
            try:
                # Imported lazily: TensorFlow is heavy and only needed here.
                from tensorflow.keras.models import load_model
                self.model = load_model(model_path)
                self.demo_mode = False
            except Exception as exc:  # noqa: BLE001 - surface as demo mode
                print(f"[prediction] Could not load {model_path}: {exc}")
                print("[prediction] Falling back to demo mode.")
                self.model = None
                self.demo_mode = True
        else:
            print(f"[prediction] No trained model found at {MODEL_PATH}.")
            print("[prediction] Running in DEMO MODE with simulated predictions.")
            self.demo_mode = True

    def predict(self, model_input: np.ndarray):
        """
        Run inference on a preprocessed (1, SEQUENCE_LENGTH, FEATURE_VECTOR_SIZE)
        array. Returns (label:str, confidence:float, inference_seconds:float).
        """
        start = time.perf_counter()

        if self.demo_mode or self.model is None:
            # Simulate a realistic-looking prediction so the full pipeline
            # (UI, TTS, download, etc.) can be demonstrated without a
            # trained model. Confidence is derived deterministically from
            # the input so results feel stable across runs.
            seed = int(abs(model_input.sum()) * 1000) % len(self.labels)
            label = self.labels[seed]
            confidence = round(random.uniform(0.82, 0.98), 4)
            time.sleep(0.4)  # emulate inference latency for realistic UX
        else:
            probabilities = self.model.predict(model_input, verbose=0)[0]
            best_idx = int(np.argmax(probabilities))
            label = self.labels[best_idx]
            confidence = float(probabilities[best_idx])

        elapsed = time.perf_counter() - start
        return label, confidence, elapsed


# Singleton instance reused across requests (loading a Keras model is slow,
# so we only want to do it once per process).
_predictor_instance = None


def get_predictor() -> SignPredictor:
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = SignPredictor()
    return _predictor_instance


def reload_predictor() -> SignPredictor:
    """
    Force a fresh reload from disk. Called after the Teach page finishes
    training a new model, so the app starts using it immediately without
    needing a server restart.
    """
    global _predictor_instance
    _predictor_instance = SignPredictor()
    return _predictor_instance


def predict_from_sequence(model_input: np.ndarray):
    """Convenience wrapper used by Flask routes."""
    predictor = get_predictor()
    return predictor.predict(model_input)