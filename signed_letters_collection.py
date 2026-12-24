import csv
import os
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

LETTERS = "abcdefghiklmnopqrstuvwxy"  # no j or z: they need movement
SAMPLES_PER_PRESS = 100
SAVE_EVERY = 3  # keep every 3rd frame so samples differ more
DATA_FILE = "hand_data.csv"

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

new_file = not os.path.exists(DATA_FILE)
file = open(DATA_FILE, "a", newline="")
writer = csv.writer(file)
if new_file:
    header = ["label", "session"]
    for i in range(21):
        header += [f"x{i}", f"y{i}", f"z{i}"]
    writer.writerow(header)

session = int(time.time())
camera = cv2.VideoCapture(0)
start = time.monotonic()
label = None
saved = 0
frames = 0

while True:
    ok, frame = camera.read()
    if not ok:
        print("Could not read from the camera")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp_ms = int((time.monotonic() - start) * 1000)
    result = detector.detect_for_video(image, timestamp_ms)

    height, width = frame.shape[:2]
    for hand in result.hand_landmarks:
        for point in hand:
            x, y = int(point.x * width), int(point.y * height)
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

    # Save a row only while recording and only if a hand is visible
    if label and result.hand_landmarks:
        frames += 1
        if frames % SAVE_EVERY == 0:
            row = [label.upper(), session]
            for p in result.hand_landmarks[0]:
                row += [p.x * width, p.y * height, p.z * width]
            writer.writerow(row)
            saved += 1
            if saved == SAMPLES_PER_PRESS:
                print(f"Finished {label.upper()}")
                file.flush()
                label = None

    if label:
        message = f"Recording {label.upper()}: {saved}/{SAMPLES_PER_PRESS}"
    else:
        message = "Make a sign, then press its letter (Esc quits)"
    cv2.putText(
        frame, message, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
    )
    cv2.imshow("Collect data", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # Esc, because q is now a letter
        break
    if label is None and chr(key) in LETTERS:
        label, saved, frames = chr(key), 0, 0

file.close()
camera.release()
cv2.destroyAllWindows()
detector.close()
