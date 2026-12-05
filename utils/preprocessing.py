"""
preprocessing.py
----------------
Prepares raw hand-landmark sequences for consumption by the trained LSTM
model: normalization, padding/truncation, and batching.
"""

import numpy as np

from utils.video_processing import SEQUENCE_LENGTH
from utils.hand_tracking import FEATURE_VECTOR_SIZE


def normalize_sequence(sequence: np.ndarray) -> np.ndarray:
    """
    Normalize landmark coordinates to reduce sensitivity to hand position,
    scale, and camera distance.

    Each frame's landmarks are centered on their own mean (translation
    invariance) and scaled by their standard deviation (scale invariance).
    Frames with no detected hand (all zeros) are left untouched to avoid
    dividing by zero.
    """
    normalized = np.zeros_like(sequence)

    for i, frame in enumerate(sequence):
        if np.allclose(frame, 0):
            normalized[i] = frame
            continue

        mean = frame.mean()
        std = frame.std()
        std = std if std > 1e-6 else 1.0
        normalized[i] = (frame - mean) / std

    return normalized


def pad_or_truncate(sequence: np.ndarray, target_length: int = SEQUENCE_LENGTH) -> np.ndarray:
    """Ensure the sequence has exactly `target_length` frames."""
    current_length = sequence.shape[0]

    if current_length == target_length:
        return sequence

    if current_length > target_length:
        return sequence[:target_length]

    pad_width = target_length - current_length
    padding = np.zeros((pad_width, sequence.shape[1]), dtype=sequence.dtype)
    return np.vstack([sequence, padding])


def prepare_model_input(sequence: np.ndarray) -> np.ndarray:
    """
    Full preprocessing pipeline: pad/truncate, normalize, and add the batch
    dimension the Keras model expects: (1, SEQUENCE_LENGTH, FEATURE_VECTOR_SIZE).
    """
    sequence = pad_or_truncate(sequence, SEQUENCE_LENGTH)
    sequence = normalize_sequence(sequence)
    sequence = sequence.reshape(1, SEQUENCE_LENGTH, FEATURE_VECTOR_SIZE)
    return sequence.astype(np.float32)
