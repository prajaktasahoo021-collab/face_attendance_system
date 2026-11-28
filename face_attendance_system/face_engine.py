"""Face detection (OpenCV) and embedding extraction (Keras FaceNet)."""
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config

Box = Tuple[int, int, int, int]  # x, y, w, h


class FaceDetector:
    """Haar-cascade frontal face detector with histogram equalisation."""

    def __init__(self, scale_factor: float = 1.1, min_neighbors: int = 5):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError(f"Could not load cascade: {path}")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors

    def detect(self, frame_bgr: np.ndarray) -> List[Box]:
        gray = cv2.equalizeHist(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
        boxes = self.cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=config.MIN_FACE_SIZE,
        )
        return [tuple(int(v) for v in b) for b in boxes]


class FaceEmbedder:
    """Wraps a pre-trained FaceNet (Keras) producing 512-d L2-normalised embeddings."""

    def __init__(self):
        from keras_facenet import FaceNet  # imported lazily: heavy TF import
        self.model = FaceNet()

    @staticmethod
    def crop(frame_bgr: np.ndarray, box: Box) -> Optional[np.ndarray]:
        """Crop with margin, resize to FaceNet input and convert to RGB."""
        h, w = frame_bgr.shape[:2]
        x, y, bw, bh = box
        m = int(config.FACE_MARGIN * max(bw, bh))
        x1, y1 = max(0, x - m), max(0, y - m)
        x2, y2 = min(w, x + bw + m), min(h, y + bh + m)
        face = frame_bgr[y1:y2, x1:x2]
        if face.size == 0:
            return None
        face = cv2.resize(face, config.FACE_SIZE, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

    def embed(self, faces_rgb: List[np.ndarray]) -> np.ndarray:
        """Return an (N, 512) array of unit-length embeddings."""
        if not faces_rgb:
            return np.empty((0, 512), dtype=np.float32)
        batch = np.stack(faces_rgb).astype("float32")
        emb = np.asarray(self.model.embeddings(batch), dtype=np.float32)
        return emb / np.linalg.norm(emb, axis=1, keepdims=True)
