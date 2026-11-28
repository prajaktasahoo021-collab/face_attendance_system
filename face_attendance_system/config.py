"""Central configuration for the Face Recognition Attendance System."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FACES_DIR = DATA_DIR / "registered_faces"      # data/registered_faces/<person_name>/*.jpg
DB_PATH = DATA_DIR / "embeddings.npz"          # registered face embeddings
ATTENDANCE_DIR = DATA_DIR / "attendance"       # one CSV per day

# Video source: 0 = local webcam, or an IP camera / phone-app stream, e.g.
#   "http://192.168.1.10:8080/video"   (IP Webcam app)
#   "rtsp://user:pass@192.168.1.20:554/stream1"
CAMERA_SOURCE = 0

# Face pipeline
FACE_SIZE = (160, 160)         # FaceNet input size
FACE_MARGIN = 0.20             # extra context around the detected box
MIN_FACE_SIZE = (60, 60)       # ignore tiny detections
PROCESS_EVERY_N_FRAMES = 3     # run detection/recognition on every Nth frame

# Matching: cosine distance on L2-normalised embeddings (0 = identical).
# Typical range for FaceNet is 0.30-0.50; tune on your own data.
MATCH_THRESHOLD = 0.40

# Attendance
SAMPLES_PER_PERSON = 10
ATTENDANCE_COOLDOWN_SEC = 60   # avoid duplicate log lines within this window
UNKNOWN_LABEL = "Unknown"

for _p in (DATA_DIR, FACES_DIR, ATTENDANCE_DIR):
    _p.mkdir(parents=True, exist_ok=True)
