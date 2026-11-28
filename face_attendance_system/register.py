"""Enroll people into the face database.

Examples
--------
Capture from the camera / IP stream:
    python register.py --name "Asha Rao" --camera

Enroll from a folder of images (data/registered_faces/<name>/*.jpg):
    python register.py --name "Asha Rao" --folder

Other actions:
    python register.py --list
    python register.py --remove "Asha Rao"
"""
import argparse
import time

import cv2

import config
from database import FaceDatabase
from face_engine import FaceDetector, FaceEmbedder
from recognize import VideoStream


def enroll_from_camera(name, source, n_samples, db, detector, embedder):
    stream = VideoStream(source)
    faces, last = [], 0.0
    print(f"Capturing {n_samples} samples for '{name}'. Look at the camera; press q to abort.")
    try:
        while len(faces) < n_samples:
            frame = stream.read()
            if frame is None:
                if cv2.waitKey(50) & 0xFF == ord("q"):
                    break
                continue
            boxes = detector.detect(frame)
            if len(boxes) == 1 and time.time() - last > 0.6:  # exactly one face, spaced samples
                face = embedder.crop(frame, boxes[0])
                if face is not None:
                    faces.append(face)
                    last = time.time()
            for (x, y, w, h) in boxes:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{len(faces)}/{n_samples}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Register", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        stream.stop()
        cv2.destroyAllWindows()
    return faces


def enroll_from_folder(name, detector, embedder):
    folder = config.FACES_DIR / name
    if not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")
    faces = []
    for img_path in sorted(folder.glob("*")):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        boxes = detector.detect(img)
        if not boxes:
            print(f"  no face found in {img_path.name}, skipped")
            continue
        largest = max(boxes, key=lambda b: b[2] * b[3])
        face = embedder.crop(img, largest)
        if face is not None:
            faces.append(face)
    return faces


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--name")
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--folder", action="store_true")
    ap.add_argument("--source", default=None, help="override camera source (index or URL)")
    ap.add_argument("--samples", type=int, default=config.SAMPLES_PER_PERSON)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--remove")
    args = ap.parse_args()

    db = FaceDatabase()
    if args.list:
        for n in db.identities():
            print(f"{n}: {db.names.count(n)} samples")
        return
    if args.remove:
        print(f"Removed {db.remove(args.remove)} samples")
        db.save()
        return
    if not args.name or not (args.camera or args.folder):
        ap.error("--name and one of --camera/--folder are required")

    detector, embedder = FaceDetector(), FaceEmbedder()
    if args.camera:
        src = args.source if args.source is not None else config.CAMERA_SOURCE
        faces = enroll_from_camera(args.name, src, args.samples, db, detector, embedder)
    else:
        faces = enroll_from_folder(args.name, detector, embedder)

    if not faces:
        raise SystemExit("No faces captured; nothing saved.")
    db.remove(args.name)  # re-enrolment replaces previous samples
    db.add(args.name, embedder.embed(faces))
    db.save()
    print(f"Enrolled '{args.name}' with {len(faces)} samples.")


if __name__ == "__main__":
    main()
