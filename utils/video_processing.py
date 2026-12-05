"""
video_processing.py
-------------------

Converts an MP4/video into a fixed-length sequence of
normalized MediaPipe hand-landmark features.

Pipeline:

    MP4
      ↓
    OpenCV
      ↓
    sample 30 frames
      ↓
    MediaPipe
      ↓
    normalized landmarks
      ↓
    interpolation for missing frames
      ↓
    (30, 126) numpy array
      ↓
    LSTM
"""

import cv2
import numpy as np

from utils.hand_tracking import (
    HandTracker,
    FEATURE_VECTOR_SIZE,
)


# -------------------------------------------------------------------
# Model input configuration
# -------------------------------------------------------------------

SEQUENCE_LENGTH = 30


# -------------------------------------------------------------------
# Frame sampling
# -------------------------------------------------------------------

def _sample_frame_indices(
    total_frames,
    sequence_length=SEQUENCE_LENGTH,
):
    """
    Select exactly sequence_length frames.

    If video has:
        >= 30 frames:
            evenly sample across video.

        < 30 frames:
            repeat the final frame.
    """

    if total_frames <= 0:
        return [0] * sequence_length

    if total_frames >= sequence_length:

        return (
            np.linspace(
                0,
                total_frames - 1,
                sequence_length,
            )
            .astype(int)
            .tolist()
        )

    indices = list(range(total_frames))

    while len(indices) < sequence_length:
        indices.append(total_frames - 1)

    return indices[:sequence_length]


# -------------------------------------------------------------------
# Missing-frame interpolation
# -------------------------------------------------------------------

def _fill_missing_frames(sequence):
    """
    Fill frames where MediaPipe failed to detect a hand.

    Instead of leaving long sequences of zeros, interpolate
    between valid frames.

    sequence shape:
        (30, 126)

    A frame is considered missing when all values are zero.
    """

    sequence = np.asarray(
        sequence,
        dtype=np.float32,
    )

    if sequence.ndim != 2:
        raise ValueError(
            f"Expected 2D sequence, got {sequence.shape}"
        )

    if sequence.shape[1] != FEATURE_VECTOR_SIZE:
        raise ValueError(
            f"Expected {FEATURE_VECTOR_SIZE} features, "
            f"got {sequence.shape[1]}"
        )

    valid = np.any(
        np.abs(sequence) > 1e-8,
        axis=1,
    )

    # Nothing detected anywhere.
    if not np.any(valid):
        return sequence

    valid_indices = np.where(valid)[0]

    # Only one valid frame.
    if len(valid_indices) == 1:
        sequence[:] = sequence[valid_indices[0]]
        return sequence

    all_indices = np.arange(
        sequence.shape[0]
    )

    for feature_idx in range(
        sequence.shape[1]
    ):

        sequence[:, feature_idx] = np.interp(
            all_indices,
            valid_indices,
            sequence[
                valid_indices,
                feature_idx,
            ],
        )

    return sequence


# -------------------------------------------------------------------
# Main video processing function
# -------------------------------------------------------------------

def extract_landmark_sequence_from_video(
    video_path,
    sequence_length=SEQUENCE_LENGTH,
    draw_debug=False,
):
    """
    Convert a video into a fixed-size landmark sequence.

    Returns:

        sequence:
            shape = (sequence_length, 126)

        annotated_frames:
            list of frames with MediaPipe landmarks.
    """

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(
            f"Could not open video file: {video_path}"
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:
        cap.release()

        raise ValueError(
            "Video contains no readable frames."
        )

    target_indices = _sample_frame_indices(
        total_frames,
        sequence_length,
    )

    # Use a set for fast lookup
    target_set = set(target_indices)

    tracker = HandTracker()

    collected = {}

    annotated_frames = []

    frame_idx = 0

    while True:

        success, frame = cap.read()

        if not success:
            break

        if frame_idx in target_set:

            results = tracker.process(frame)

            vector = tracker.extract_landmark_vector(
                results
            )

            collected[frame_idx] = vector

            if draw_debug:

                annotated_frames.append(
                    tracker.draw_landmarks(
                        frame.copy(),
                        results,
                    )
                )

        frame_idx += 1

    cap.release()

    tracker.close()

    if not collected:
        raise ValueError(
            "No frames could be read from the uploaded video."
        )

    # ---------------------------------------------------------------
    # Reconstruct exact sampled order
    # ---------------------------------------------------------------

    ordered_indices = _sample_frame_indices(
        total_frames,
        sequence_length,
    )

    sequence = np.array(
        [
            collected.get(
                index,
                np.zeros(
                    FEATURE_VECTOR_SIZE,
                    dtype=np.float32,
                ),
            )
            for index in ordered_indices
        ],
        dtype=np.float32,
    )

    # ---------------------------------------------------------------
    # Fill frames where hand detection failed
    # ---------------------------------------------------------------

    sequence = _fill_missing_frames(
        sequence
    )

    # ---------------------------------------------------------------
    # Final shape validation
    # ---------------------------------------------------------------

    expected_shape = (
        sequence_length,
        FEATURE_VECTOR_SIZE,
    )

    if sequence.shape != expected_shape:

        raise ValueError(
            f"Invalid sequence shape: "
            f"{sequence.shape}; "
            f"expected {expected_shape}"
        )

    return sequence, annotated_frames


# -------------------------------------------------------------------
# Webcam processing
# -------------------------------------------------------------------

def process_webcam_frame(
    frame_bgr,
    tracker: HandTracker,
):
    """
    Process one webcam frame.

    Returns:

        vector
        annotated frame
        hand_detected
    """

    results = tracker.process(
        frame_bgr
    )

    vector = tracker.extract_landmark_vector(
        results
    )

    annotated = tracker.draw_landmarks(
        frame_bgr.copy(),
        results,
    )

    hand_detected = (
        tracker.hand_count(results) > 0
    )

    return (
        vector,
        annotated,
        hand_detected,
    )