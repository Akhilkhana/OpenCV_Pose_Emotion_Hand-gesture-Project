"""
Pose Estimation Module
Uses MediaPipe Pose Landmarker (new Tasks API - compatible with mediapipe 0.10.18+)
"""

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
    (9,10),(11,12),(11,13),(13,15),(12,14),(14,16),
    (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28)
]


class PoseEstimator:
    def __init__(self):
        base_options = mp_python.BaseOptions(
            model_asset_path=self._get_model()
        )
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

    def _get_model(self):
        import urllib.request, os
        model_path = "pose_landmarker_lite.task"
        if not os.path.exists(model_path):
            print("[INFO] Downloading pose model (~5MB)...")
            url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
            urllib.request.urlretrieve(url, model_path)
            print("[INFO] Pose model downloaded.")
        return model_path

    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self.landmarker.detect(mp_image)

        if results.pose_landmarks:
            for pose in results.pose_landmarks:
                self._draw_landmarks(frame, pose)
            cv2.putText(frame, "Pose: Detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "Pose: No person detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return frame, results

    def _draw_landmarks(self, frame, landmarks):
        h, w = frame.shape[:2]
        points = {}
        for i, lm in enumerate(landmarks):
            cx, cy = int(lm.x * w), int(lm.y * h)
            points[i] = (cx, cy)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

        for a, b in POSE_CONNECTIONS:
            if a in points and b in points:
                cv2.line(frame, points[a], points[b], (0, 200, 0), 2)

        if all(k in points for k in [11, 13, 15]):
            angle = self._calc_angle(points[11], points[13], points[15])
            cv2.putText(frame, f"L-Elbow:{int(angle)}deg", points[13],
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

    @staticmethod
    def _calc_angle(a, b, c):
        a, b, c = np.array(a), np.array(b), np.array(c)
        ba, bc = a - b, c - b
        cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

    def release(self):
        self.landmarker.close()
