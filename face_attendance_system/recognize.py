"""Real-time face recognition attendance from a webcam / IP camera stream.

Usage:
    python recognize.py                       # uses config.CAMERA_SOURCE
    python recognize.py --source "http://192.168.1.10:8080/video"
Press 'q' to quit.
"""
import argparse
import threading
import time

import cv2

import config
from attendance import AttendanceLogger
from database import FaceDatabase
from face_engine import FaceDetector, FaceEmbedder


def parse_source(src):
    """'0' -> 0 (local webcam); anything else is treated as a URL/path."""
    return int(src) if isinstance(src, str) and src.isdigit() else src


class VideoStream:
    """Threaded reader that always exposes the latest frame.

    Network cameras buffer frames; reading in a background thread prevents
    the recogniser from falling behind real time. Reconnects on failure.
    """

    def __init__(self, source):
        self.source = parse_source(source)
        self.cap = cv2.VideoCapture(self.source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._frame = None
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()

    def _update(self):
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                print("Stream lost; reconnecting in 2 s ...")
                self.cap.release()
                time.sleep(2)
                self.cap = cv2.VideoCapture(self.source)
                continue
            with self._lock:
                self._frame = frame

    def read(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self):
        self._running = False
        self._thread.join(timeout=2)
        self.cap.release()


def draw(frame, results):
    for (x, y, w, h), name, dist in results:
        known = name != config.UNKNOWN_LABEL
        color = (0, 200, 0) if known else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label = f"{name} ({dist:.2f})"
        cv2.rectangle(frame, (x, y - 24), (x + w, y), color, -1)
        cv2.putText(frame, label, (x + 4, y - 7), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(config.CAMERA_SOURCE))
    ap.add_argument("--threshold", type=float, default=config.MATCH_THRESHOLD)
    args = ap.parse_args()

    db = FaceDatabase()
    if not db.names:
        raise SystemExit("Face database is empty. Run register.py first.")
    print(f"Loaded {len(db.identities())} identities: {', '.join(db.identities())}")

    detector, embedder, logger = FaceDetector(), FaceEmbedder(), AttendanceLogger()
    stream = VideoStream(args.source)

    results, frame_idx = [], 0
    try:
        while True:
            frame = stream.read()
            if frame is None:
                if cv2.waitKey(30) & 0xFF == ord("q"):
                    break
                continue

            frame_idx += 1
            if frame_idx % config.PROCESS_EVERY_N_FRAMES == 0:
                boxes = detector.detect(frame)
                crops = [(b, embedder.crop(frame, b)) for b in boxes]
                crops = [(b, c) for b, c in crops if c is not None]
                results = []
                if crops:
                    embs = embedder.embed([c for _, c in crops])
                    for (box, _), emb in zip(crops, embs):
                        name, dist = db.match(emb, args.threshold)
                        results.append((box, name, dist))
                        if name != config.UNKNOWN_LABEL and logger.mark(name, dist):
                            print(f"[ATTENDANCE] {name} marked present")

            draw(frame, results)
            cv2.imshow("Attendance", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        stream.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
