"""BNI face recognition demo.
Put one photo per member in the 'people' folder, named like 'Ravi Kumar.jpg'.
Run:  python face_demo.py          (laptop webcam)
      python face_demo.py 1        (second camera)
      python face_demo.py rtmp://... (network stream)
Press q to quit.
"""
import sys, urllib.request
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).parent
BASE = "https://github.com/opencv/opencv_zoo/raw/main/models/"
DETECTOR = "face_detection_yunet/face_detection_yunet_2023mar.onnx"
RECOGNIZER = "face_recognition_sface/face_recognition_sface_2021dec.onnx"
THRESHOLD = 0.40  # raise if wrong names appear, lower if members show as Unknown


def model(path):
    file = HERE / Path(path).name
    if not file.exists():
        print("Downloading", file.name)
        urllib.request.urlretrieve(BASE + path, file)
    return str(file)


detector = cv2.FaceDetectorYN.create(model(DETECTOR), "", (320, 320), 0.8)
recognizer = cv2.FaceRecognizerSF.create(model(RECOGNIZER), "")


def faces_in(img):
    detector.setInputSize((img.shape[1], img.shape[0]))
    found = detector.detect(img)[1]
    return [] if found is None else found


def signature(img, face):
    return recognizer.feature(recognizer.alignCrop(img, face)).copy()


def register():
    members = {}
    for path in sorted((HERE / "people").glob("*")):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print("Cannot read:", path.name)
            continue
        scale = 1000 / max(img.shape[:2])
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale)
        faces = faces_in(img)
        if len(faces) == 0:
            print("No face found:", path.name)
            continue
        largest = max(faces, key=lambda f: f[2] * f[3])
        members[path.stem] = signature(img, largest)
    return members


def identify(sig, members):
    best_name, best = "Unknown", THRESHOLD
    for name, known in members.items():
        score = recognizer.match(sig, known, cv2.FaceRecognizerSF_FR_COSINE)
        if score > best:
            best_name, best = name, score
    return best_name


def main():
    members = register()
    print(f"Registered {len(members)} members")
    if not members:
        sys.exit("Add photos to the 'people' folder first.")
    source = sys.argv[1] if len(sys.argv) > 1 else "0"
    cam = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cam.isOpened():
        sys.exit("Could not open the camera.")
    seen = set()
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        for face in faces_in(frame):
            name = identify(signature(frame, face), members)
            x, y, w, h = face[:4].astype(int)
            colour = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
            cv2.putText(frame, name, (x, max(y - 10, 25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)
            if name != "Unknown" and name not in seen:
                seen.add(name)
                print("Present:", name)
        cv2.imshow("BNI Face Demo", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
