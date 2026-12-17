"""BNI member recognition dashboard.
Put one photo per member in the 'people' folder, named like 'Ravi Kumar.jpg'.
Optionally describe members in members.json (see members.example.json).
Run:  python face_demo.py                 (laptop webcam)
      python face_demo.py 1               (second camera)
      python face_demo.py rtmp://...      (network stream)
      python face_demo.py --fullscreen    (presentation mode)
Keys: F full screen   M mute   T test audio   R reload members.json   Q / Esc quit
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
WINDOW = "BNI Member Recognition"
PHOTO_TYPES = (".jpg", ".jpeg", ".png")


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


def avatar_crop(img, face, size=256):
    """Square, face-centred crop used for the profile card picture."""
    x, y, w, h = face[:4]
    side = max(w, h) * 1.9
    cx, cy = x + w / 2, y + h / 2 - h * 0.05
    x0, y0 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    x1, y1 = int(min(cx + side / 2, img.shape[1])), int(min(cy + side / 2, img.shape[0]))
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    s = max(crop.shape[:2])  # pad to a square so the face is never stretched
    pad = np.full((s, s, 3), 24, np.uint8)
    oy, ox = (s - crop.shape[0]) // 2, (s - crop.shape[1]) // 2
    pad[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return cv2.resize(pad, (size, size), interpolation=cv2.INTER_AREA)


def register():
    """Returns (signatures by name, avatar crops by name). Bad entries are skipped."""
    members, avatars = {}, {}
    folder = HERE / "people"
    if not folder.is_dir():
        print("No 'people' folder found.")
        return members, avatars
    for path in sorted(folder.glob("*")):
        try:
            if not path.is_file() or path.suffix.lower() not in PHOTO_TYPES:
                continue
            img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print("Cannot read:", path.name)
                continue
            scale = 1000 / max(img.shape[:2])
            if scale < 1:
                img = cv2.resize(img, None, fx=scale, fy=scale)
            faces = faces_in(img)
            if len(faces) == 0:  # hard photos (partly covered face): retry with a lower bar, registration only
                detector.setScoreThreshold(0.5)
                try:
                    faces = faces_in(img)
                finally:
                    detector.setScoreThreshold(0.8)
            if len(faces) == 0:
                print("No face found:", path.name)
                continue
            largest = max(faces, key=lambda f: f[2] * f[3])
            members[path.stem] = signature(img, largest)
            avatars[path.stem] = avatar_crop(img, largest)
        except Exception as err:  # one bad photo must never stop the app
            print(f"Skipping {path.name}: {err}")
    return members, avatars


def identify(sig, members):
    best_name, best = "Unknown", THRESHOLD
    for name, known in members.items():
        score = recognizer.match(sig, known, cv2.FaceRecognizerSF_FR_COSINE)
        if score > best:
            best_name, best = name, score
    return best_name


view = (0, 0, 1.0)  # (x offset, y offset, scale) of the dashboard inside the window, for the mouse


def fit_to_window(canvas):
    """Letterbox the dashboard into the window so it never stretches."""
    global view
    view = (0, 0, 1.0)
    try:
        _, _, ww, wh = cv2.getWindowImageRect(WINDOW)
    except cv2.error:
        return canvas
    if ww < 2 or wh < 2 or (ww, wh) == (canvas.shape[1], canvas.shape[0]):
        return canvas
    s = min(ww / canvas.shape[1], wh / canvas.shape[0])
    nw, nh = int(canvas.shape[1] * s), int(canvas.shape[0] * s)
    ox, oy = (ww - nw) // 2, (wh - nh) // 2
    out = np.zeros((wh, ww, 3), np.uint8)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    out[oy:oy + nh, ox:ox + nw] = cv2.resize(canvas, (nw, nh), interpolation=interp)
    view = (ox, oy, s)
    return out


def set_fullscreen(on):
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)
    if not on:
        cv2.resizeWindow(WINDOW, 1280, 720)


def main():
    from audio_engine import AudioManager
    from dashboard import Dashboard
    from members import MemberDirectory

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fullscreen = "--fullscreen" in sys.argv[1:]
    members, avatars = register()
    print(f"Registered {len(members)} members")
    if not members:
        sys.exit("Add photos to the 'people' folder first.")
    source = args[0] if args else "0"
    cam = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cam.isOpened():
        sys.exit("Could not open the camera.")

    directory = MemberDirectory()
    audio = AudioManager()  # never raises: no device / missing files just means silent mode
    audio.prewarm([directory.spoken_name(n) for n in members])
    dash = Dashboard(directory, avatars, len(members), audio)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)

    def on_mouse(event, x, y, flags, param):
        ox, oy, s = view
        dash.handle_mouse(event, (x - ox) / s, (y - oy) / s)

    cv2.setMouseCallback(WINDOW, on_mouse)
    if fullscreen:
        set_fullscreen(True)
    dash.presentation = fullscreen
    last_check = 0.0
    bad_reads = 0
    import time
    while True:
        ok, frame = cam.read()
        if not ok:  # cameras often drop a few frames while warming up: only quit after ~3 s of failures
            bad_reads += 1
            if bad_reads > 90:
                print("Camera stopped delivering frames.")
                break
            cv2.waitKey(30)
            continue
        bad_reads = 0
        if time.time() - last_check > 2:  # pick up members.json edits live
            last_check = time.time()
            directory.reload()
        detections = []
        for face in faces_in(frame):
            name = identify(signature(frame, face), members)
            detections.append((tuple(face[:4].astype(int)), name))
        cv2.imshow(WINDOW, fit_to_window(dash.render(frame, detections)))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in (ord("f"), ord("F")):
            fullscreen = not fullscreen
            dash.presentation = fullscreen
            set_fullscreen(fullscreen)
        if key in (ord("m"), ord("M")):
            audio.set_muted(not audio.muted)
        if key in (ord("t"), ord("T")):
            dash.test_audio()
        if key in (ord("r"), ord("R")):
            directory.reload(force=True)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
    cam.release()
    audio.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
