"""Professional real-time UI for the trained hand-gesture MLP.

The inference path deliberately remains: MediaPipe -> normalized landmarks ->
saved StandardScaler -> MLP -> softmax.  This module only adds presentation.
"""

from __future__ import annotations

import pickle
import re
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch
from mediapipe.python.solutions import drawing_styles as mp_drawing_styles
from mediapipe.python.solutions import drawing_utils as mp_drawing
from mediapipe.python.solutions import hands as mp_hands

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import HIDDEN_SIZES, INPUT_DIM, LABEL_ENCODER_PATH, MODELS_DIR, SCALER_PATH
from src.landmark_utils import extract_normalized_landmarks
from src.model_mlp import GestureMLP


WINDOW_NAME = "Gesture Recognition"
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (55, 200, 80)
YELLOW = (0, 215, 255)
RED = (50, 70, 235)
WHITE = (255, 255, 255)
PANEL = (25, 25, 25)


def load_model(model_path: Path, input_dim: int, num_classes: int) -> GestureMLP:
    model = GestureMLP(input_dim=input_dim, hidden_dims=HIDDEN_SIZES, num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def readable_gesture_label(label: str) -> str:
    """Convert dataset labels such as ``01_palm_moved`` to ``Palm Moved``."""
    without_prefix = re.sub(r"^\d+_", "", label)
    return without_prefix.replace("_", " ").title()


def get_handedness(results: Any) -> str:
    if results.multi_handedness:
        return results.multi_handedness[0].classification[0].label
    return "Unknown"


def hand_bounding_box(hand_landmarks: Any, frame_shape: tuple[int, ...], padding: int = 20) -> tuple[int, int, int, int]:
    """Return a clipped, padded pixel bounding box for a MediaPipe hand."""
    height, width = frame_shape[:2]
    xs = [int(landmark.x * width) for landmark in hand_landmarks.landmark]
    ys = [int(landmark.y * height) for landmark in hand_landmarks.landmark]
    return (
        max(0, min(xs) - padding),
        max(0, min(ys) - padding),
        min(width - 1, max(xs) + padding),
        min(height - 1, max(ys) + padding),
    )


def confidence_color(confidence: float) -> tuple[int, int, int]:
    if confidence >= 0.95:
        return GREEN
    if confidence >= 0.80:
        return YELLOW
    return RED


def draw_text(frame: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int] = WHITE, scale: float = 0.62) -> None:
    cv2.putText(frame, text, origin, FONT, scale, color, 2, cv2.LINE_AA)


def draw_status_panel(frame: np.ndarray, fps: float, gesture: str, confidence: float, handedness: str, color: tuple[int, int, int]) -> None:
    """Draw the readable top-left model status panel."""
    cv2.rectangle(frame, (10, 10), (320, 145), PANEL, thickness=0)
    draw_text(frame, f"FPS: {fps:.0f}", (22, 38))
    draw_text(frame, f"Gesture: {gesture}", (22, 65), color)
    draw_text(frame, f"Confidence: {confidence * 100:.1f}%", (22, 92), color)
    draw_text(frame, f"Hand: {handedness}", (22, 119))


def draw_confidence_bar(frame: np.ndarray, confidence: float, color: tuple[int, int, int]) -> None:
    """Draw a bottom-aligned confidence bar without covering the hand."""
    height, width = frame.shape[:2]
    left, right, bottom, bar_height = 20, width - 20, height - 28, 18
    top = bottom - bar_height
    filled_right = left + int((right - left) * confidence)
    cv2.rectangle(frame, (left, top), (right, bottom), WHITE, 1)
    cv2.rectangle(frame, (left, top), (filled_right, bottom), color, thickness=-1)
    draw_text(frame, "Confidence", (left, top - 10), scale=0.55)
    draw_text(frame, f"{confidence * 100:.1f}%", (max(left, right - 85), top - 10), color, scale=0.55)


def draw_no_hand_overlay(frame: np.ndarray, fps: float) -> None:
    """Show a clear, temporary message until MediaPipe detects a hand."""
    height, width = frame.shape[:2]
    message = "No Hand Detected"
    text_size, _ = cv2.getTextSize(message, FONT, 0.85, 2)
    x = (width - text_size[0]) // 2
    y = height // 2
    cv2.rectangle(frame, (x - 16, y - text_size[1] - 16), (x + text_size[0] + 16, y + 16), PANEL, thickness=-1)
    draw_text(frame, message, (x, y), RED, scale=0.85)
    draw_text(frame, f"FPS: {fps:.0f}", (22, 38))


def draw_hand_overlay(frame: np.ndarray, results: Any, gesture: str, confidence: float, handedness: str, fps: float) -> None:
    """Draw skeleton, dynamic hand box, status panel, and confidence bar."""
    hand_landmarks = results.multi_hand_landmarks[0]
    color = confidence_color(confidence)
    left, top, right, bottom = hand_bounding_box(hand_landmarks, frame.shape)

    mp_drawing.draw_landmarks(
        frame,
        hand_landmarks,
        mp_hands.HAND_CONNECTIONS,
        mp_drawing_styles.get_default_hand_landmarks_style(),
        mp_drawing_styles.get_default_hand_connections_style(),
    )
    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
    draw_status_panel(frame, fps, gesture, confidence, handedness, color)
    draw_confidence_bar(frame, confidence, color)


def main() -> None:
    model_path = MODELS_DIR / "best_mlp.pth"
    for artifact_path, artifact_name in (
        (model_path, "Trained model"),
        (LABEL_ENCODER_PATH, "Label encoder"),
        (SCALER_PATH, "Scaler"),
    ):
        if not artifact_path.exists():
            raise FileNotFoundError(f"{artifact_name} not found: {artifact_path}")

    label_encoder = load_pickle(LABEL_ENCODER_PATH)
    scaler = load_pickle(SCALER_PATH)
    model = load_model(model_path, input_dim=INPUT_DIM, num_classes=len(label_encoder.classes_))
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.5,
    )
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        hands.close()
        raise RuntimeError("Unable to access webcam")

    previous_time = perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            current_time = perf_counter()
            fps = 1.0 / max(current_time - previous_time, 1e-6)
            previous_time = current_time

            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            landmarks = extract_normalized_landmarks(results)
            if landmarks is None:
                draw_no_hand_overlay(frame, fps)
            else:
                # Keep the trained inference transform and classifier unchanged.
                scaled_landmarks = scaler.transform([landmarks])[0]
                features = torch.tensor(scaled_landmarks, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    probabilities = torch.softmax(model(features), dim=1)
                    predicted_index = probabilities.argmax(dim=1).item()
                    confidence = probabilities.max().item()

                predicted_label = label_encoder.inverse_transform([predicted_index])[0]
                draw_hand_overlay(
                    frame=frame,
                    results=results,
                    gesture=readable_gesture_label(str(predicted_label)),
                    confidence=confidence,
                    handedness=get_handedness(results),
                    fps=fps,
                )

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
