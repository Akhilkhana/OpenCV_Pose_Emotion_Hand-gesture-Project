"""
Image Segmentation Module
Uses MediaPipe Image Segmenter (new Tasks API - compatible with mediapipe 0.10.18+)
Modes: background blur, silhouette. (Selfie segmentation via new API)
"""

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


class ImageSegmentor:
    MODES = ["blur", "replace", "silhouette"]

    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.mode = "blur"
        self._mode_idx = 0
        self.bg_image = None
        self.segmentor = self._init_segmentor()

    def _get_model(self):
        import urllib.request, os
        model_path = "selfie_segmenter.tflite"
        if not os.path.exists(model_path):
            print("[INFO] Downloading segmentation model (~1MB)...")
            url = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
            urllib.request.urlretrieve(url, model_path)
            print("[INFO] Segmentation model downloaded.")
        return model_path

    def _init_segmentor(self):
        base_options = mp_python.BaseOptions(
            model_asset_path=self._get_model()
        )
        options = vision.ImageSegmenterOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            output_category_mask=True
        )
        return vision.ImageSegmenter.create_from_options(options)

    def cycle_mode(self):
        self._mode_idx = (self._mode_idx + 1) % len(self.MODES)
        self.mode = self.MODES[self._mode_idx]

    def set_background(self, image_path):
        bg = cv2.imread(image_path)
        if bg is not None:
            self.bg_image = bg

    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self.segmentor.segment(mp_image)

        # Get mask from category mask
        mask = results.category_mask.numpy_view()
        fg_mask = (mask == 1).astype(np.uint8)
        mask_3ch = cv2.merge([fg_mask, fg_mask, fg_mask])

        if self.mode == "blur":
            output = self._apply_blur(frame, mask_3ch)
        elif self.mode == "replace":
            output = self._apply_replace(frame, mask_3ch)
        else:
            output = self._apply_silhouette(frame, fg_mask)

        cv2.putText(output, f"Seg mode: {self.mode}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(output, "Press 'M' to cycle modes", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        return output, fg_mask

    def _apply_blur(self, frame, mask_3ch):
        blurred = cv2.GaussianBlur(frame, (55, 55), 0)
        return np.where(mask_3ch.astype(bool), frame, blurred)

    def _apply_replace(self, frame, mask_3ch):
        if self.bg_image is None:
            bg = np.full_like(frame, (20, 20, 20))
        else:
            bg = cv2.resize(self.bg_image, (frame.shape[1], frame.shape[0]))
        return np.where(mask_3ch.astype(bool), frame, bg)

    def _apply_silhouette(self, frame, mask):
        silhouette = np.zeros_like(frame)
        silhouette[mask == 1] = (0, 200, 255)
        return cv2.addWeighted(frame, 0.3, silhouette, 0.7, 0)

    def release(self):
        self.segmentor.close()
