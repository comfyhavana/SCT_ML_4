from __future__ import annotations

import numpy as np

# Landmark index for the middle finger MCP joint (used as the scale reference).
# See: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
MIDDLE_MCP_INDEX = 9

# Canonical handedness: all samples are normalized as if performed by this hand.
CANONICAL_HANDEDNESS = "Right"

# Minimum wrist-to-middle-MCP distance to consider a detection non-degenerate.
MIN_SCALE_EPSILON = 1e-6


def normalize_landmarks(coords: np.ndarray, handedness_label: str | None) -> np.ndarray | None:
    """Normalize raw MediaPipe hand landmarks to be translation-, scale-, and
    handedness-invariant.

    Args:
        coords: array of shape (21, 3) with raw (x, y, z) landmark coordinates.
        handedness_label: "Left" or "Right" as reported by MediaPipe's
            multi_handedness output, or None if unavailable.

    Returns:
        A flattened (63,) normalized feature vector, or None if the detection
        is degenerate (near-zero scale) and should be treated as a failure.
    """
    wrist = coords[0]
    translated = coords - wrist

    scale = float(np.linalg.norm(translated[MIDDLE_MCP_INDEX]))
    if scale < MIN_SCALE_EPSILON:
        return None

    normalized = translated / scale

    # Mirror x-axis so every sample is expressed in one consistent hand
    # orientation, regardless of which physical hand was used.
    if handedness_label is not None and handedness_label != CANONICAL_HANDEDNESS:
        normalized[:, 0] = -normalized[:, 0]

    return normalized.reshape(-1)


def coords_from_landmark_list(hand_landmarks) -> np.ndarray:
    """Convert a MediaPipe NormalizedLandmarkList into an (21, 3) numpy array."""
    return np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark], dtype=np.float32)


def extract_normalized_landmarks(results) -> np.ndarray | None:
    """Given a MediaPipe Hands `process()` result, return the normalized
    (63,) feature vector for the first detected hand, or None if no hand
    was detected or the detection was degenerate.
    """
    if not results.multi_hand_landmarks:
        return None

    hand_landmarks = results.multi_hand_landmarks[0]
    coords = coords_from_landmark_list(hand_landmarks)

    handedness_label = None
    if results.multi_handedness:
        handedness_label = results.multi_handedness[0].classification[0].label

    return normalize_landmarks(coords, handedness_label)