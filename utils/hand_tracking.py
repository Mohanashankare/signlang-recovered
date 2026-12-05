"""
hand_tracking.py
----------------
MediaPipe hand detection and normalized landmark feature extraction.

Each frame produces:
    2 hands × 21 landmarks × 3 coordinates = 126 features

The important part is that the landmarks are normalized relative to
the wrist and hand size. This makes the model less sensitive to:
    - hand position in the camera
    - distance from camera
    - different image sizes

The same function is used during dataset preparation and prediction.
"""

import cv2
import numpy as np

try:
    import mediapipe as mp

    MEDIAPIPE_AVAILABLE = (
        hasattr(mp, "solutions")
        and hasattr(mp.solutions, "hands")
    )
except ImportError:
    MEDIAPIPE_AVAILABLE = False


# -------------------------------------------------------------------
# Constants
# -------------------------------------------------------------------

NUM_HANDS = 2
LANDMARKS_PER_HAND = 21
COORDS_PER_LANDMARK = 3

FEATURE_VECTOR_SIZE = (
    NUM_HANDS
    * LANDMARKS_PER_HAND
    * COORDS_PER_LANDMARK
)


class HandTracker:
    """
    Detects up to two hands and converts them into a fixed
    126-feature vector.

    Hand ordering:
        slot 0 = hand on the left side of image
        slot 1 = hand on the right side of image

    This is more stable than relying on MediaPipe detection order.
    """

    def __init__(
        self,
        static_image_mode=False,
        max_num_hands=NUM_HANDS,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ):
        self.hands = None
        self.mp_drawing = None
        self.mp_drawing_styles = None
        self.mp_hands = None

        if not MEDIAPIPE_AVAILABLE:
            print(
                "[hand_tracking] MediaPipe legacy Hands API is not available."
            )
            return

        try:
            self.mp_hands = mp.solutions.hands
            self.mp_drawing = mp.solutions.drawing_utils
            self.mp_drawing_styles = mp.solutions.drawing_styles

            self.hands = self.mp_hands.Hands(
                static_image_mode=static_image_mode,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )

        except Exception as exc:
            print(
                f"[hand_tracking] Could not initialize MediaPipe Hands: {exc}"
            )
            self.hands = None

    # ----------------------------------------------------------------
    # MediaPipe processing
    # ----------------------------------------------------------------

    def process(self, frame_bgr):
        """
        Process one OpenCV BGR frame.

        Returns:
            MediaPipe results object, or None.
        """

        if self.hands is None:
            return None

        frame_rgb = cv2.cvtColor(
            frame_bgr,
            cv2.COLOR_BGR2RGB
        )

        frame_rgb.flags.writeable = False

        results = self.hands.process(frame_rgb)

        return results

    # ----------------------------------------------------------------
    # Landmark normalization
    # ----------------------------------------------------------------

    @staticmethod
    def _normalize_hand(hand_landmarks):
        """
        Convert one hand's 21 landmarks into normalized coordinates.

        Step 1:
            Make wrist (landmark 0) the origin.

        Step 2:
            Normalize by the largest distance from the wrist.

        This reduces sensitivity to:
            - hand position
            - hand size
            - camera distance
        """

        points = np.array(
            [
                [lm.x, lm.y, lm.z]
                for lm in hand_landmarks.landmark
            ],
            dtype=np.float32,
        )

        # Wrist is landmark 0
        wrist = points[0].copy()

        # Move wrist to origin
        points = points - wrist

        # Calculate hand scale
        distances = np.linalg.norm(points, axis=1)

        scale = float(np.max(distances))

        # Avoid division by zero
        if scale < 1e-6:
            scale = 1.0

        points = points / scale

        return points

    # ----------------------------------------------------------------
    # Feature extraction
    # ----------------------------------------------------------------

    def extract_landmark_vector(self, results):
        """
        Convert MediaPipe results into a fixed 126-value vector.

        Layout:

            first 63 values  = left-side hand
            next 63 values   = right-side hand

        Each hand:
            21 landmarks × 3 coordinates
        """

        vector = np.zeros(
            FEATURE_VECTOR_SIZE,
            dtype=np.float32
        )

        if (
            results is None
            or not getattr(results, "multi_hand_landmarks", None)
        ):
            return vector

        detected_hands = []

        for hand_landmarks in results.multi_hand_landmarks:

            normalized = self._normalize_hand(hand_landmarks)

            # Wrist x coordinate in original image coordinates.
            # Used only for stable left/right image ordering.
            wrist_x = float(hand_landmarks.landmark[0].x)

            detected_hands.append(
                {
                    "x": wrist_x,
                    "points": normalized,
                }
            )

        # Sort according to position in image.
        #
        # Smaller x = left side of image
        # Larger x  = right side of image
        detected_hands.sort(
            key=lambda item: item["x"]
        )

        # Keep maximum two hands
        detected_hands = detected_hands[:NUM_HANDS]

        for hand_idx, hand_data in enumerate(detected_hands):

            points = hand_data["points"]

            offset = (
                hand_idx
                * LANDMARKS_PER_HAND
                * COORDS_PER_LANDMARK
            )

            for landmark_idx in range(
                LANDMARKS_PER_HAND
            ):

                base = (
                    offset
                    + landmark_idx
                    * COORDS_PER_LANDMARK
                )

                vector[base:base + 3] = points[
                    landmark_idx
                ]

        return vector

    # ----------------------------------------------------------------
    # Number of detected hands
    # ----------------------------------------------------------------

    @staticmethod
    def hand_count(results):
        """
        Return number of detected hands.
        """

        if (
            results is None
            or not getattr(results, "multi_hand_landmarks", None)
        ):
            return 0

        return min(
            len(results.multi_hand_landmarks),
            NUM_HANDS
        )

    # ----------------------------------------------------------------
    # Visualization
    # ----------------------------------------------------------------

    def draw_landmarks(self, frame_bgr, results):
        """
        Draw detected hand landmarks on a frame.
        """

        if (
            self.hands is None
            or results is None
            or not getattr(
                results,
                "multi_hand_landmarks",
                None,
            )
        ):
            return frame_bgr

        for hand_landmarks in results.multi_hand_landmarks:

            self.mp_drawing.draw_landmarks(
                frame_bgr,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style(),
            )

        return frame_bgr

    # ----------------------------------------------------------------
    # Cleanup
    # ----------------------------------------------------------------

    def close(self):
        if self.hands is not None:
            self.hands.close()
            self.hands = None