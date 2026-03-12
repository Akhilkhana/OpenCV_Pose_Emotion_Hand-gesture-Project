"""
Emotion Detection Module
Uses DeepFace to classify facial emotions in real-time.
Detects: angry, disgust, fear, happy, sad, surprise, neutral
"""

import cv2
import numpy as np
from deepface import DeepFace


EMOTION_COLORS = {
    "happy":    (0, 255, 0),
    "sad":      (255, 100, 0),
    "angry":    (0, 0, 255),
    "surprise": (0, 255, 255),
    "fear":     (128, 0, 128),
    "disgust":  (0, 128, 128),
    "neutral":  (200, 200, 200),
}

class EmotionDetector:
    def __init__(self, frame_skip=5):
        """
        frame_skip: Run DeepFace every N frames for performance.
        """
        self.frame_skip = frame_skip
        self.frame_count = 0
        self.last_results = []

    def process(self, frame):
        """
        Detect emotions on faces in the frame.
        Returns annotated frame and list of emotion results.
        """
        self.frame_count += 1

        if self.frame_count % self.frame_skip == 0:
            try:
                analysis = DeepFace.analyze(
                    frame,
                    actions=["emotion"],
                    enforce_detection=False,
                    silent=True
                )
                self.last_results = analysis if isinstance(analysis, list) else [analysis]
            except Exception:
                self.last_results = []

        for face in self.last_results:
            region = face.get("region", {})
            x, y, w, h = region.get("x", 0), region.get("y", 0), \
                         region.get("w", 0), region.get("h", 0)
            dominant = face.get("dominant_emotion", "unknown")
            emotions  = face.get("emotion", {})
            color = EMOTION_COLORS.get(dominant, (255, 255, 255))

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Label above box
            cv2.putText(frame, dominant.upper(), (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # Emotion bar chart overlay
            frame = self._draw_emotion_bars(frame, emotions, x + w + 10, y)

        if not self.last_results:
            cv2.putText(frame, "Emotion: No face detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return frame, self.last_results

    def _draw_emotion_bars(self, frame, emotions, start_x, start_y):
        """Draw a mini bar chart of all emotion confidences."""
        bar_width = 80
        bar_height = 10
        spacing = 14

        for i, (emotion, score) in enumerate(emotions.items()):
            y_pos = start_y + i * spacing
            filled = int((score / 100) * bar_width)
            color = EMOTION_COLORS.get(emotion, (200, 200, 200))

            cv2.rectangle(frame, (start_x, y_pos),
                          (start_x + bar_width, y_pos + bar_height), (50, 50, 50), -1)
            cv2.rectangle(frame, (start_x, y_pos),
                          (start_x + filled, y_pos + bar_height), color, -1)
            cv2.putText(frame, f"{emotion[:3]} {score:.0f}%",
                        (start_x + bar_width + 5, y_pos + bar_height - 1),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

        return frame
