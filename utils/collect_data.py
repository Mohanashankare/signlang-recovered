"""
collect_data.py
----------------
Interactive webcam data collector. Instead of manually assembling a
dataset, run this script, sign a word in front of your webcam a few times,
and it automatically extracts hand landmarks and saves them in the exact
folder structure utils/train_model.py expects:

    dataset/
      hello/
        sample_001.npy
        sample_002.npy
      thank_you/
        sample_001.npy
      ...

Usage (from the project root, inside your PyCharm terminal / venv):

    python -m utils.collect_data --label hello --samples 15
    python -m utils.collect_data --label thank_you --samples 15
    python -m utils.collect_data --label yes --samples 15
    ... repeat for every word you want the model to learn ...

Then train:

    python -m utils.train_model --dataset dataset/ --epochs 100

Controls while running:
    SPACE  -> record one sample (a short 30-frame burst while you sign)
    Q      -> quit early
"""

import argparse
import os
import time

import cv2
import numpy as np

from utils.hand_tracking import HandTracker, FEATURE_VECTOR_SIZE
from utils.video_processing import SEQUENCE_LENGTH


def record_one_sample(cap, tracker: HandTracker) -> np.ndarray:
    """
    Captures SEQUENCE_LENGTH consecutive frames starting the moment the
    user presses SPACE, extracting a landmark vector from each, and
    returns the (SEQUENCE_LENGTH, FEATURE_VECTOR_SIZE) sequence.
    """
    frames_collected = []

    while len(frames_collected) < SEQUENCE_LENGTH:
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)  # mirror for a natural "look in a mirror" feel
        results = tracker.process(frame)
        vector = tracker.extract_landmark_vector(results)
        annotated = tracker.draw_landmarks(frame.copy(), results)

        frames_collected.append(vector)

        progress = int((len(frames_collected) / SEQUENCE_LENGTH) * 100)
        cv2.putText(annotated, f"RECORDING... {progress}%", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("SignalHand — Data Collector", annotated)
        cv2.waitKey(1)

    return np.array(frames_collected, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Record webcam samples for one sign-language label.")
    parser.add_argument("--label", required=True, help="Word/phrase this batch of recordings represents, e.g. 'hello'")
    parser.add_argument("--samples", type=int, default=15, help="How many recordings to capture for this label")
    parser.add_argument("--dataset-dir", default="dataset", help="Root dataset directory")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam device index (0 is usually the default camera)")
    args = parser.parse_args()

    label_slug = args.label.strip().lower().replace(" ", "_")
    label_dir = os.path.join(args.dataset_dir, label_slug)
    os.makedirs(label_dir, exist_ok=True)

    existing = [f for f in os.listdir(label_dir) if f.endswith(".npy")]
    start_index = len(existing) + 1

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {args.camera_index}.")

    tracker = HandTracker()

    print(f"\nCollecting samples for label: '{args.label}'  ->  {label_dir}")
    print(f"Already have {len(existing)} sample(s); will add {args.samples} more.")
    print("Press SPACE to record each sample, Q to quit early.\n")

    recorded = 0
    try:
        while recorded < args.samples:
            success, frame = cap.read()
            if not success:
                continue
            frame = cv2.flip(frame, 1)

            preview = frame.copy()
            cv2.putText(preview, f"Label: {args.label}  |  {recorded}/{args.samples} recorded",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(preview, "SPACE = record   Q = quit",
                        (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow("SignalHand — Data Collector", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                print("Recording... sign now.")
                sequence = record_one_sample(cap, tracker)
                sample_path = os.path.join(label_dir, f"sample_{start_index + recorded:03d}.npy")
                np.save(sample_path, sequence)
                recorded += 1
                print(f"Saved {sample_path}  ({recorded}/{args.samples})")
                time.sleep(0.5)  # brief pause before the next capture
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    print(f"\nDone. {recorded} new sample(s) saved for '{args.label}'.")
    print("Repeat this command for each additional word, then run:")
    print("  python -m utils.train_model --dataset dataset/ --epochs 100")


if __name__ == "__main__":
    main()