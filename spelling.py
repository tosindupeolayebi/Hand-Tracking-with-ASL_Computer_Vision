import subprocess
import sys
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MIN_CONFIDENCE = 0.4  # ignore guesses the model is unsure about
FRAMES_NEEDED = 20  # same letter this many frames in a row before speaking

model = joblib.load("asl_model.joblib")


def normalise(points):
    """Must be the same as in the training script."""
    points = points.reshape(21, 3)
    points = points - points[0]
    points = points / np.linalg.norm(points, axis=1).max()
    return points.flatten()


def speak(text):
    """Speak in a separate process so the video does not freeze."""
    code = (
        "import sys, pyttsx3; e = pyttsx3.init(); " "e.say(sys.argv[1]); e.runAndWait()"
    )
    subprocess.Popen([sys.executable, "-c", code, text])


options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)
camera = cv2.VideoCapture(0)
start = time.monotonic()
previous = None  # letter seen in the last frame
count = 0  # how many frames in a row we have seen it
spoken = None  # last letter added to the word
word = ""  # letters collected so far
last_hand = time.monotonic()  # when a hand was last visible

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
    letter = None
    message = "Show a sign (Esc quits)"

    if result.hand_landmarks:
        last_hand = time.monotonic()
        hand = result.hand_landmarks[0]
        for p in hand:
            cv2.circle(frame, (int(p.x * width), int(p.y * height)), 5, (0, 255, 0), -1)
        row = np.array([[p.x * width, p.y * height, p.z * width] for p in hand])
        probabilities = model.predict_proba([normalise(row)])[0]
        best = probabilities.argmax()
        if probabilities[best] >= MIN_CONFIDENCE:
            letter = model.classes_[best]
            message = f"{letter}  ({probabilities[best]:.0%})"
        else:
            message = f"Not sure ({model.classes_[best]}? {probabilities[best]:.0%})"
    else:
        spoken = None  # removing your hand lets you repeat a letter
        # Hand away for 2 seconds means the word is finished
        if word and time.monotonic() - last_hand > 2:
            speak(word.lower())
            word = ""

    count = count + 1 if letter == previous else 1
    previous = letter
    if letter and count >= FRAMES_NEEDED and letter != spoken:
        speak(str(letter))
        word += str(letter)
        spoken = letter

    cv2.putText(frame, message, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.putText(
        frame,
        f"Word: {word}",
        (10, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (255, 255, 255),
        2,
    )
    cv2.imshow("ASL Beginner System", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # Esc quits
        break
    if key == 32 and word:  # Space says the word now
        speak(word.lower())
        word = ""
    if key == 8:  # Backspace removes a wrong letter
        word = word[:-1]

camera.release()
cv2.destroyAllWindows()
detector.close()
