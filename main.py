"""Eye-controlled mouse with voice typing. Q or Esc quits."""
import time
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np
import pyautogui

import voice
from gaze import CLOSED_RATIO, BlinkClicker, eye_features, fit, predict

MODEL = Path(__file__).parent / "face_landmarker.task"
URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
       "face_landmarker/float16/1/face_landmarker.task")
SMOOTHING = 0.2   # lower = steadier but slower
MARGIN = 5        # keeps gaze away from PyAutoGUI's fail-safe corners


def create_landmarker():
    if not MODEL.exists():
        print("Downloading face landmark model")
        part = MODEL.with_suffix(".part")
        urlretrieve(URL, part)
        part.rename(MODEL)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        num_faces=1)
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def read(camera, landmarker):
    ok, frame = camera.read()
    if not ok:
        raise SystemExit("Camera not available.")
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks:
        return frame, None
    height, width = frame.shape[:2]
    return frame, eye_features(result.face_landmarks[0], width, height)


def calibrate(camera, landmarker, screen_w, screen_h):
    """Look at 9 dots in turn so gaze can be mapped to the screen."""
    features, targets = [], []
    cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("Calibration", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    for fy in (0.1, 0.5, 0.9):
        for fx in (0.1, 0.5, 0.9):
            target = (int(fx * screen_w), int(fy * screen_h))
            canvas = np.zeros((screen_h, screen_w, 3), np.uint8)
            cv2.circle(canvas, target, 20, (0, 255, 0), -1)
            cv2.imshow("Calibration", canvas)
            start = time.time()
            while time.time() - start < 2.0:
                _, data = read(camera, landmarker)
                # skip the first second while the eyes move to the dot
                if data and time.time() - start > 1.0 and data[1] > CLOSED_RATIO:
                    features.append(data[0])
                    targets.append(target)
                if cv2.waitKey(1) & 0xFF == 27:
                    raise SystemExit("Calibration cancelled.")
    cv2.destroyWindow("Calibration")
    if len(features) < 30:
        raise SystemExit("Face not seen clearly. Improve lighting and retry.")
    return fit(features, targets)


def main():
    screen_w, screen_h = pyautogui.size()
    landmarker, camera = create_landmarker(), cv2.VideoCapture(0)
    weights = calibrate(camera, landmarker, screen_w, screen_h)
    stop_voice = voice.start()
    clicker = BlinkClicker()
    position = np.array(pyautogui.position(), dtype=float)
    print("Running. Long blink = click. Q or Esc in the preview quits.")
    try:
        while True:
            frame, data = read(camera, landmarker)
            if data:
                feature, openness = data
                if openness >= CLOSED_RATIO:   # hold the cursor while blinking
                    goal = np.clip(predict(weights, feature), MARGIN,
                                   [screen_w - MARGIN, screen_h - MARGIN])
                    position += SMOOTHING * (goal - position)
                    pyautogui.moveTo(*position, _pause=False)
                if clicker.update(openness, time.time()):
                    pyautogui.click()
            else:
                clicker.closed_at = None
            cv2.imshow("Eye mouse", cv2.resize(frame, (320, 240)))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    except pyautogui.FailSafeException:
        print("Stopped: mouse moved to a screen corner.")
    finally:
        stop_voice.set()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
