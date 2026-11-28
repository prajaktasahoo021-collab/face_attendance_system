# Face Recognition Attendance System

Real-time attendance using FaceNet embeddings (Keras/TensorFlow), OpenCV for
face detection and IP-camera capture, NumPy for array processing, and Pandas
for attendance records.

## Project Structure

```
face_attendance_system/
├── config.py            # Central settings (paths, camera source, thresholds)
├── face_engine.py       # Face detection (OpenCV) + embedding extraction (Keras FaceNet)
├── database.py          # Registered-face store and cosine-distance matching
├── attendance.py        # Pandas-based attendance logging and monthly summary
├── register.py          # Enroll new people (camera or image folder)
├── recognize.py         # Real-time recognition + attendance marking (main app)
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── data/                # Created automatically on first run
    ├── registered_faces/        # Optional: <person_name>/*.jpg for folder enrollment
    ├── embeddings.npz           # Registered face embeddings and names
    └── attendance/              # attendance_YYYY-MM-DD.csv (one file per day)
```

## What Each File Does

| File | Role |
|------|------|
| `config.py` | Single place for settings: camera source (webcam index, HTTP or RTSP URL), face size, detection margin, match threshold, frame-skip rate, attendance cooldown, and data folder paths. Creates the `data/` folders. |
| `face_engine.py` | `FaceDetector` finds faces with an OpenCV Haar cascade. `FaceEmbedder` crops, resizes (160x160) and converts each face, then produces a 512-d L2-normalised FaceNet embedding. |
| `database.py` | `FaceDatabase` stores names with embeddings (`embeddings.npz`). Supports add, remove, list, save and load. `match()` returns the closest identity by cosine distance, or "Unknown" above the threshold. |
| `attendance.py` | `AttendanceLogger` writes one row per person per day (Name, Date, Time, Distance) to a daily CSV using Pandas, prevents duplicates, and provides `monthly_summary()`. |
| `register.py` | Command-line enrollment tool. Captures samples from the camera or reads images from a folder, then saves embeddings. Also supports `--list` and `--remove`. |
| `recognize.py` | Main application. `VideoStream` reads the IP camera in a background thread (with auto-reconnect), then the loop detects, embeds and matches faces, draws labels and marks attendance. Press `q` to quit. |
| `requirements.txt` | Python package list. |

## Pipeline

IP camera / webcam -> threaded frame reader -> Haar face detection ->
crop + resize (160x160) -> FaceNet embedding (512-d, L2-normalised) ->
cosine-distance match vs. registered database -> overlay identity ->
Pandas attendance CSV (one row per person per day).

## Requirements

- Python 3.9 - 3.11 (3.10 recommended; TensorFlow support varies by version)
- A webcam, or an IP camera / phone app stream (e.g. "IP Webcam") reachable on the network
- Python packages (installed from `requirements.txt`):
  - `tensorflow>=2.12` (Keras backend)
  - `keras-facenet==0.3.2` (pre-trained FaceNet; weights download on first run, so internet is needed once)
  - `mtcnn>=0.1.1` (dependency of keras-facenet)
  - `opencv-python>=4.8` (detection, video capture, display)
  - `numpy>=1.23`
  - `pandas>=2.0`
- A desktop environment, since OpenCV windows are used (`cv2.imshow`)

## How to Run

1. Install dependencies:

       pip install -r requirements.txt

2. Set `CAMERA_SOURCE` in `config.py`, for example `http://<phone-ip>:8080/video`
   or an RTSP URL. You can also pass `--source` on the command line.

3. Register people:

       python register.py --name "Asha Rao" --camera

   Or use photos placed in `data/registered_faces/<name>/`:

       python register.py --name "Ravi Kumar" --folder

   Other commands:

       python register.py --list
       python register.py --remove "Asha Rao"

4. Start recognition:

       python recognize.py

   Attendance is written to `data/attendance/attendance_YYYY-MM-DD.csv`.
   Press `q` in the video window to quit.

## Tuning

- `MATCH_THRESHOLD` (cosine distance, default 0.40): lower is stricter. Choose
  it from the FAR/FRR trade-off on held-out images.
- `PROCESS_EVERY_N_FRAMES`: raise it on slower machines.
- Enroll 10+ samples per person under varied pose and lighting.

## Limitations

- Haar cascades handle frontal faces only; swap `FaceDetector` for MTCNN or
  YuNet to improve robustness.
- No liveness detection, so a photo of a person can spoof the system.
