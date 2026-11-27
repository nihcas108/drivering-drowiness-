import csv
import os
import time
from collections import deque
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np

try:
    import winsound  # Windows beep
except ImportError:
    winsound = None

# ---- MediaPipe Face Mesh landmark indices ----
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT = 13, 14, 78, 308
NOSE, FOREHEAD, CHIN, FACE_L, FACE_R = 1, 10, 152, 234, 454

CALIB_SECONDS = 5
PERCLOS_WINDOW = 30          # seconds
MAR_THRESHOLD = 0.6          # mouth open ratio for a yawn
os.makedirs("outputs", exist_ok=True)
LOG_FILE = os.path.join("outputs", "events.csv")


def pt(lm, i, w, h):
    return np.array([lm[i].x * w, lm[i].y * h])


def ear(lm, idx, w, h):
    p = [pt(lm, i, w, h) for i in idx]
    return (np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (
        2.0 * np.linalg.norm(p[0] - p[3]))


def mar(lm, w, h):
    v = np.linalg.norm(pt(lm, MOUTH_TOP, w, h) - pt(lm, MOUTH_BOTTOM, w, h))
    hz = np.linalg.norm(pt(lm, MOUTH_LEFT, w, h) - pt(lm, MOUTH_RIGHT, w, h))
    return v / hz


def head_down_ratio(lm):
    # nose position between forehead and chin (rises when the head tilts down)
    return (lm[NOSE].y - lm[FOREHEAD].y) / (lm[CHIN].y - lm[FOREHEAD].y)


def yaw_ratio(lm):
    # nose position between the two sides of the face (0.5 = looking straight)
    return (lm[NOSE].x - lm[FACE_L].x) / (lm[FACE_R].x - lm[FACE_L].x)


class Timer:
    """Measures how long a condition has been continuously true."""
    def __init__(self):
        self.start = None

    def update(self, cond):
        now = time.time()
        if cond:
            if self.start is None:
                self.start = now
            return now - self.start
        self.start = None
        return 0.0


def state_from_score(s):
    if s < 20:
        return "NORMAL", (0, 200, 0)
    if s < 40:
        return "CAUTION", (0, 215, 255)
    if s < 70:
        return "WARNING", (0, 140, 255)
    return "CRITICAL", (0, 0, 255)


def main():
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise RuntimeError("Could not open the webcam.")

    t_closed, t_yawn, t_down, t_away, t_noface = (Timer() for _ in range(5))
    closed_hist = deque()        # (time, 0/1) for PERCLOS
    calib_ears, calib_down = [], []
    calib_start = time.time()
    ear_thr, down_base = None, None
    last_state, last_beep = "NORMAL", 0
    fps_t, fps = time.time(), 0.0

    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            csv.writer(f).writerow(["timestamp", "state", "score", "reason"])

    while True:
        ok, frame = cam.read()
        if not ok:
            print("Could not read a camera frame.")
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        now = time.time()
        reasons, score = [], 0
        e = m = 0.0
        perclos = 0.0

        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            e = (ear(lm, LEFT_EYE, w, h) + ear(lm, RIGHT_EYE, w, h)) / 2
            m = mar(lm, w, h)
            down, yaw = head_down_ratio(lm), yaw_ratio(lm)
            t_noface.update(False)

            if ear_thr is None:  # calibration stage
                calib_ears.append(e)
                calib_down.append(down)
                left = CALIB_SECONDS - (now - calib_start)
                cv2.putText(frame, f"Calibrating... look at the road ({left:0.0f}s)",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                if left <= 0:
                    ear_thr = 0.75 * float(np.median(calib_ears))
                    down_base = float(np.median(calib_down))
            else:
                closed = e < ear_thr
                closed_for = t_closed.update(closed)
                yawn_for = t_yawn.update(m > MAR_THRESHOLD)
                down_for = t_down.update(down > down_base + 0.07)
                away_for = t_away.update(yaw < 0.3 or yaw > 0.7)

                closed_hist.append((now, 1 if closed else 0))
                while closed_hist and now - closed_hist[0][0] > PERCLOS_WINDOW:
                    closed_hist.popleft()
                perclos = sum(v for _, v in closed_hist) / max(1, len(closed_hist))

                score += min(60, closed_for * 30)
                score += min(25, perclos * 100)
                if closed_for > 1.0:
                    reasons.append("eyes closed")
                if yawn_for > 1.0:
                    score += 15
                    reasons.append("yawning")
                if down_for > 1.0:
                    score += 20
                    reasons.append("head nodding")
                if away_for > 2.0:
                    score += 20
                    reasons.append("looking away")
        else:
            absent = t_noface.update(True)
            if absent > 2.0:
                score += 50
                reasons.append("no face")

        score = int(min(100, score))
        state, color = state_from_score(score)

        # log state changes and sound the alarm
        if state != last_state:
            with open(LOG_FILE, "a", newline="") as f:
                csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"),
                                        state, score, ", ".join(reasons)])
            last_state = state
        if state in ("WARNING", "CRITICAL") and now - last_beep > 1.0:
            last_beep = now
            if winsound:
                winsound.Beep(1200 if state == "CRITICAL" else 800, 250)

        # on-screen dashboard
        fps = 0.9 * fps + 0.1 / max(1e-6, now - fps_t)
        fps_t = now
        cv2.rectangle(frame, (0, h - 110), (w, h), (30, 30, 30), -1)
        cv2.putText(frame, f"STATE: {state}  (risk {score}/100)", (15, h - 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(frame, f"EAR {e:.2f}  MAR {m:.2f}  PERCLOS {perclos*100:.0f}%  FPS {fps:.0f}",
                    (15, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, ", ".join(reasons) if reasons else "driver OK", (15, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        if state in ("WARNING", "CRITICAL"):
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 8)

        cv2.imshow("Driver Monitoring System", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            ear_thr, calib_ears, calib_down, calib_start = None, [], [], time.time()

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
