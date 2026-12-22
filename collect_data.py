
import cv2
import mediapipe as mp
import pandas as pd
import numpy as np

from pathlib import Path

# ==========================================
# ZORO PRO - DATA COLLECTION
# ==========================================

LABELS = list("ABCDEFGHIJKLMNOPQRST")
SAMPLES_PER_LABEL = 1
MAX_HANDS = 2

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = DATA_DIR / "hand_sign_data.csv"

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Each hand has 21 landmarks x 3 coordinates.
# Two hands = 126 features.
columns = [f"feature_{i}" for i in range(126)] + ["label"]

data = []

if CSV_PATH.exists():
    old_data = pd.read_csv(CSV_PATH)
    if not old_data.empty:
        print("Existing dataset found.")
        print("Starting a fresh collection for A-T.")
        
# Start fresh so the file contains exactly 20 samples.
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Webcam could not be opened.")
    raise SystemExit

current_label_index = 0
captured = 0

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=MAX_HANDS,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    print("ZORO PRO DATA COLLECTION STARTED")
    print("Show your hand sign and press SPACE to capture.")
    print("Press Q to quit.")

    while current_label_index < len(LABELS):

        success, frame = cap.read()

        if not success:
            print("Could not read webcam.")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        features = [0.0] * 126
        detected_hands = 0

        if results.multi_hand_landmarks:
            detected_hands = len(results.multi_hand_landmarks)

            # Store landmarks in consistent Left/Right slots.
            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks,
                results.multi_handedness
            ):
                hand_name = handedness.classification[0].label

                start = 0 if hand_name == "Left" else 63

                hand_features = []
                for landmark in hand_landmarks.landmark:
                    hand_features.extend([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

                features[start:start + 63] = hand_features

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

        label = LABELS[current_label_index]

        cv2.putText(
            frame,
            f"ZORO PRO | LETTER: {label}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Hands detected: {detected_hands}/2",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Progress: {current_label_index}/20",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "SPACE = Capture | Q = Quit",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow("ZORO PRO - Hand Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord(" ") and results.multi_hand_landmarks:

            row = features + [label]
            data.append(row)

            captured += 1

            # Save after every capture.
            pd.DataFrame(data, columns=columns).to_csv(
                CSV_PATH,
                index=False
            )

            print(f"Captured {label}: {captured}/20")

            current_label_index += 1

            if current_label_index < len(LABELS):
                print(f"Next letter: {LABELS[current_label_index]}")

    cap.release()
    cv2.destroyAllWindows()

print("\nCOLLECTION FINISHED")
print(f"Total samples collected: {captured}")
print(f"Dataset saved at: {CSV_PATH}")
