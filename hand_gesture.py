"""
Hand Gesture Recognition Module
Uses MediaPipe Hand Landmarker (new Tasks API - compatible with mediapipe 0.10.18+)
Recognizes: Thumbs Up, Peace, Fist, Open Hand, Pointing
"""

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

GESTURE_LABELS = {
    "thumbs_up": "Thumbs Up",
    "peace":     "Peace",
    "fist":      "Fist",
    "open_hand": "Open Hand",
    "pointing":  "Pointing",
    "unknown":   "Unknown",
}


class HandGestureRecognizer:
    def __init__(self, max_hands=2):
        base_options = mp_python.BaseOptions(
            model_asset_path=self._get_model()
        )
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_hands,
            running_mode=vision.RunningMode.IMAGE
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

    def _get_model(self):
        import urllib.request, os
        model_path = "hand_landmarker.task"
        if not os.path.exists(model_path):
            print("[INFO] Downloading hand model (~9MB)...")
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            urllib.request.urlretrieve(url, model_path)
            print("[INFO] Hand model downloaded.")
        return model_path

    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self.landmarker.detect(mp_image)
        hand_data = []

        if results.hand_landmarks:
            for i, hand_lm in enumerate(results.hand_landmarks):
                handedness = results.handedness[i][0].display_name
                self._draw_landmarks(frame, hand_lm)
                gesture = self._classify_gesture(hand_lm)
                hand_data.append((gesture, handedness))

                wrist = hand_lm[0]
                h, w = frame.shape[:2]
                cx, cy = int(wrist.x * w), int(wrist.y * h)
                label = f"{handedness}: {GESTURE_LABELS[gesture]}"
                cv2.putText(frame, label, (cx - 40, cy + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        else:
            cv2.putText(frame, "Hands: None detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return frame, hand_data

    def _draw_landmarks(self, frame, landmarks):
        h, w = frame.shape[:2]
        points = {}
        for i, lm in enumerate(landmarks):
            cx, cy = int(lm.x * w), int(lm.y * h)
            points[i] = (cx, cy)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)
        for a, b in HAND_CONNECTIONS:
            if a in points and b in points:
                cv2.line(frame, points[a], points[b], (255, 200, 0), 2)

    def _classify_gesture(self, landmarks):
        tips = [4, 8, 12, 16, 20]
        mids = [3, 6, 10, 14, 18]
        fingers_up = []
        fingers_up.append(1 if landmarks[tips[0]].x < landmarks[mids[0]].x else 0)
        for i in range(1, 5):
            fingers_up.append(1 if landmarks[tips[i]].y < landmarks[mids[i]].y else 0)
        total_up = sum(fingers_up)

        if fingers_up == [1, 0, 0, 0, 0]: return "thumbs_up"
        if fingers_up == [0, 1, 1, 0, 0]: return "peace"
        if total_up == 0:                  return "fist"
        if total_up == 5:                  return "open_hand"
        if fingers_up == [0, 1, 0, 0, 0]: return "pointing"
        return "unknown"

    def release(self):
        self.landmarker.close()
