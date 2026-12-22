
from flask import Flask, Response, jsonify, request, send_from_directory
from pathlib import Path
from collections import Counter, deque
import threading
import webbrowser

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

app = Flask(__name__, static_folder=None)

BASE = Path(__file__).resolve().parent
FRONTEND = BASE / "frontend"
CSV_FILE = BASE / "dataset" / "raw" / "hand_sign_data.csv"

camera = None
camera_lock = threading.Lock()
state_lock = threading.Lock()

detection_on = False
history = deque(maxlen=5)

prediction = {
    "hand_detected": False,
    "letter": None,
    "confidence": 0,
    "status": "CAMERA OFF"
}

samples = []
labels = []


# LOAD DATASET
def normalize(values):
    points = np.array(values, dtype=np.float32).reshape(21, 3)
    points -= points[0]
    scale = np.max(np.linalg.norm(points[:, :2], axis=1))

    if scale > 0:
        points /= scale

    return points.flatten()


def load_data():
    if not CSV_FILE.exists():
        print("Dataset not found:", CSV_FILE)
        return

    data = pd.read_csv(CSV_FILE)

    for _, row in data.iterrows():
        label = str(row.iloc[-1]).strip().upper()
        values = pd.to_numeric(
            row.iloc[:-1], errors="coerce"
        ).fillna(0).to_numpy(dtype=np.float32)

        if len(values) >= 126:
            first = values[:63]
            second = values[63:126]
            values = first if np.linalg.norm(first) > 0.0001 else second

        if len(values) < 63:
            continue

        samples.append(normalize(values[:63]))
        labels.append(label)

    print("Loaded", len(samples), "samples.")
    print("Letters:", sorted(set(labels)))


load_data()


# RECOGNISE LETTER
def recognise(features):
    if not samples:
        return None, 0

    current = normalize(features)
    distances = [np.linalg.norm(current - item) for item in samples]

    index = int(np.argmin(distances))
    distance = float(distances[index])

    if distance > 1.5:
        return None, 0

    history.append(labels[index])
    letter = Counter(history).most_common(1)[0][0]
    similarity = int(max(0, min(100, (1 - distance / 1.5) * 100)))

    return letter, similarity


def set_status(hand=False, letter=None, confidence=0, status=""):
    with state_lock:
        prediction.update({
            "hand_detected": hand,
            "letter": letter,
            "confidence": confidence,
            "status": status
        })


# CAMERA
def start_camera():
    global camera

    with camera_lock:
        if camera is not None and camera.isOpened():
            return True, "Camera is already on."

        new_camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        if not new_camera.isOpened():
            new_camera.release()
            return False, "Cannot open camera. Check camera permissions."

        new_camera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        new_camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        camera = new_camera

    history.clear()
    set_status(status="CAMERA ON")
    return True, "Camera started."


def stop_camera():
    global camera, detection_on

    with state_lock:
        detection_on = False

    with camera_lock:
        old_camera = camera
        camera = None

        if old_camera is not None:
            old_camera.release()

    history.clear()
    set_status(status="CAMERA OFF")


# WEBCAM VIDEO
def video_frames():
    hands_module = mp.solutions.hands
    draw = mp.solutions.drawing_utils

    with hands_module.Hands(
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands:

        while True:
            with camera_lock:
                current = camera

                if current is None:
                    break

                success, frame = current.read()

            if not success:
                with camera_lock:
                    if camera is not current:
                        break
                continue

            frame = cv2.flip(frame, 1)

            with state_lock:
                active = detection_on

            letter = None

            if active:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)

                if result.multi_hand_landmarks:
                    hand = result.multi_hand_landmarks[0]
                    draw.draw_landmarks(
                        frame, hand, hands_module.HAND_CONNECTIONS
                    )

                    features = []
                    for point in hand.landmark:
                        features.extend([point.x, point.y, point.z])

                    letter, confidence = recognise(features)

                    if letter:
                        set_status(
                            True, letter, confidence, "HAND DETECTED"
                        )
                    else:
                        set_status(
                            True, None, 0, "SIGN NOT RECOGNISED"
                        )
                else:
                    history.clear()
                    set_status(
                        False, None, 0, "SEARCHING FOR HAND"
                    )
            else:
                set_status(
                    False, None, 0, "DETECTION PAUSED"
                )

            cv2.rectangle(frame, (12, 12), (340, 95), (20, 20, 20), -1)
            cv2.putText(
                frame,
                "LETTER: " + (letter or "--"),
                (25, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (80, 255, 130),
                2
            )

            ok, buffer = cv2.imencode(".jpg", frame)
            if ok:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + buffer.tobytes() + b"\r\n"
                )


# WEBSITE
@app.route("/")
def home():
    return send_from_directory(FRONTEND, "index.html")


@app.route("/style.css")
def css():
    return send_from_directory(FRONTEND, "style.css")


@app.route("/script.js")
def js():
    return send_from_directory(FRONTEND, "script.js")


# CAMERA BUTTONS
@app.route("/api/camera/start", methods=["POST"])
def camera_start():
    ok, message = start_camera()
    return jsonify({"success": ok, "message": message}), 200 if ok else 500


@app.route("/api/camera/stop", methods=["POST"])
def camera_stop():
    stop_camera()
    return jsonify({"success": True, "message": "Camera stopped."})


# DETECTION BUTTON
@app.route("/api/detection", methods=["POST"])
def detection():
    global detection_on

    data = request.get_json(silent=True) or {}
    enabled = bool(data.get("enabled", False))

    with camera_lock:
        running = camera is not None and camera.isOpened()

    if enabled and not running:
        return jsonify({
            "success": False,
            "message": "Start the camera first."
        }), 400

    with state_lock:
        detection_on = enabled

    history.clear()
    set_status(status="DETECTION ON" if enabled else "DETECTION PAUSED")

    return jsonify({"success": True, "enabled": enabled})


# PREDICTION
@app.route("/api/prediction", methods=["GET"])
def get_prediction():
    with state_lock:
        result = dict(prediction)
        result["detection_enabled"] = detection_on

    with camera_lock:
        result["camera_running"] = camera is not None and camera.isOpened()

    return jsonify(result)


# VIDEO
@app.route("/video_feed", methods=["GET"])
def video_feed():
    with camera_lock:
        running = camera is not None and camera.isOpened()

    if not running:
        return "Camera is off", 400

    return Response(
        video_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":
    print("ZORO PRO is starting...")
    print("Samples loaded:", len(samples))
    print("Open: http://127.0.0.1:5000")

    threading.Timer(
        1.5,
        lambda: webbrowser.open("http://127.0.0.1:5000")
    ).start()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True,
        use_reloader=False
    )
