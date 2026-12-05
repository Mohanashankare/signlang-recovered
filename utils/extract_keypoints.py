"""
Step 1: Extract MediaPipe Holistic keypoints from every video in the
INCLUDE/ISL dataset and save each video as a .npy sequence of feature
vectors. This is the slow, one-time preprocessing step.

Expected input dataset structure (INCLUDE dataset default layout):

    dataset/
        Category1/
            Word1/
                video1.mp4
                video2.mp4
            Word2/
                video1.mp4
        Category2/
            Word3/
                ...

The LABEL for each video is taken as the name of its immediate parent
folder (e.g. "Word1"). If your dataset only has one level
(dataset/Word1/video.mp4) that also works fine.

Output structure mirrors the input, but stores .npy files instead of
videos:

    processed_data/
        Word1/
            video1.npy
            video2.npy
        Word2/
            ...
"""

import os
import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path

# ---------------------------------------------------------------------
# CONFIG - change these two paths for your project
# ---------------------------------------------------------------------
DATASET_DIR = "dataset"            # where your raw INCLUDE videos live
OUTPUT_DIR = "processed_data"      # where extracted keypoints will go
VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv")

mp_holistic = mp.solutions.holistic


def extract_keypoints(results):
    """
    Flatten pose + face + both hands landmarks into one 1D feature vector.
    Face landmarks are optional (heavy) - here we keep pose + hands only,
    which is usually enough for sign language and much faster.
    """
    pose = np.array([[r.x, r.y, r.z, r.visibility] for r in
                      results.pose_landmarks.landmark]).flatten() \
        if results.pose_landmarks else np.zeros(33 * 4)

    left_hand = np.array([[r.x, r.y, r.z] for r in
                           results.left_hand_landmarks.landmark]).flatten() \
        if results.left_hand_landmarks else np.zeros(21 * 3)

    right_hand = np.array([[r.x, r.y, r.z] for r in
                            results.right_hand_landmarks.landmark]).flatten() \
        if results.right_hand_landmarks else np.zeros(21 * 3)

    return np.concatenate([pose, left_hand, right_hand])


def process_video(video_path, holistic):
    cap = cv2.VideoCapture(str(video_path))
    sequence = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = holistic.process(frame_rgb)

        keypoints = extract_keypoints(results)
        sequence.append(keypoints)

    cap.release()
    return np.array(sequence)  # shape: (num_frames, feature_dim)


def find_all_videos(dataset_dir):
    """Walk the dataset and yield (video_path, label) pairs."""
    for root, _, files in os.walk(dataset_dir):
        for f in files:
            if f.lower().endswith(VIDEO_EXTENSIONS):
                video_path = Path(root) / f
                label = video_path.parent.name  # leaf folder = label
                yield video_path, label


def main():
    videos = list(find_all_videos(DATASET_DIR))
    print(f"Found {len(videos)} videos across dataset.")

    if len(videos) == 0:
        print(f"No videos found under '{DATASET_DIR}'. "
              f"Check DATASET_DIR path and VIDEO_EXTENSIONS.")
        return

    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1,
    ) as holistic:
        for i, (video_path, label) in enumerate(videos):
            out_dir = Path(OUTPUT_DIR) / label
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / (video_path.stem + ".npy")

            if out_path.exists():
                continue  # skip already-processed videos (resume support)

            sequence = process_video(video_path, holistic)

            if sequence.shape[0] == 0:
                print(f"  [skip] no frames read: {video_path}")
                continue

            np.save(out_path, sequence)
            print(f"[{i+1}/{len(videos)}] {label:30s} -> {out_path} "
                  f"({sequence.shape[0]} frames)")

    print("\nDone. Keypoints saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()