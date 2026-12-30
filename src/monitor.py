import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT = 13, 14, 78, 308
NOSE, FOREHEAD, CHIN, FACE_L, FACE_R = 1, 10, 152, 234, 454


def _pt(lm, index, width, height):
    return np.array([lm[index].x * width, lm[index].y * height])


def ear(lm, indices, width, height):
    p = [_pt(lm, i, width, height) for i in indices]
    return (
        np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    ) / (2.0 * np.linalg.norm(p[0] - p[3]))


def mar(lm, width, height):
    vertical = np.linalg.norm(
        _pt(lm, MOUTH_TOP, width, height)
        - _pt(lm, MOUTH_BOTTOM, width, height)
    )
    horizontal = np.linalg.norm(
        _pt(lm, MOUTH_LEFT, width, height)
        - _pt(lm, MOUTH_RIGHT, width, height)
    )
    return vertical / horizontal


def head_down_ratio(lm):
    return (lm[NOSE].y - lm[FOREHEAD].y) / (
        lm[CHIN].y - lm[FOREHEAD].y
    )


def yaw_ratio(lm):
    return (lm[NOSE].x - lm[FACE_L].x) / (
        lm[FACE_R].x - lm[FACE_L].x
    )


class Timer:
    def __init__(self):
        self.start = None

    def update(self, condition):
        now = time.time()
        if condition:
            if self.start is None:
                self.start = now
            return now - self.start
        self.start = None
        return 0.0


class PhoneUseDetector:
    def __init__(self):
        model_path = (
            Path(__file__).resolve().parents[1]
            / "models"
            / "efficientdet_lite0.tflite"
        )
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Phone detector model not found at {model_path}. "
                "Run: python scripts/download_phone_model.py"
            )
        options = vision.ObjectDetectorOptions(
            base_options=mp_python.BaseOptions(
                model_asset_buffer=model_path.read_bytes()
            ),
            score_threshold=0.5,
            max_results=10,
        )
        self.detector = vision.ObjectDetector.create_from_options(options)

    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(image)
        phones = []
        for detection in result.detections:
            category = detection.categories[0]
            label = (category.category_name or "").casefold()
            if label not in ("cell phone", "mobile phone", "phone"):
                continue
            box = detection.bounding_box
            phones.append(
                (
                    box.origin_x,
                    box.origin_y,
                    box.width,
                    box.height,
                    category.score,
                )
            )
        return phones

    def close(self):
        self.detector.close()


class DrowsinessMonitor:
    def __init__(
        self,
        calibration_seconds=5,
        perclos_window=30,
        mar_threshold=0.6,
        ear_factor=0.75,
        head_drop_threshold=0.07,
    ):
        self.calibration_seconds = calibration_seconds
        self.perclos_window = perclos_window
        self.mar_threshold = mar_threshold
        self.ear_factor = ear_factor
        self.head_drop_threshold = head_drop_threshold

        self.phone_detector = PhoneUseDetector()
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.reset_calibration()

    def reset_calibration(self):
        self.ear_threshold = None
        self.down_base = None
        self.calibration_ears = []
        self.calibration_down = []
        self.calibration_start = time.time()

        self.closed_timer = Timer()
        self.yawn_timer = Timer()
        self.down_timer = Timer()
        self.away_timer = Timer()
        self.no_face_timer = Timer()
        self.phone_timer = Timer()
        self.closed_history = deque()
        self.last_state = "NORMAL"
        self.last_phone_warning = False
        self.phone_boxes = []
        self.frame_count = 0

    def update(self, frame, detect_phone=True):
        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        result = self.face_mesh.process(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )
        self.frame_count += 1
        if detect_phone and self.frame_count % 3 == 0:
            self.phone_boxes = self.phone_detector.detect(frame)
        elif not detect_phone:
            self.phone_boxes = []

        for x, y, box_width, box_height, confidence in self.phone_boxes:
            cv2.rectangle(
                frame,
                (x, y),
                (x + box_width, y + box_height),
                (0, 0, 255),
                2,
            )
            cv2.putText(
                frame,
                f"PHONE {confidence:.0%}",
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        phone_for = self.phone_timer.update(bool(self.phone_boxes))
        phone_warning = detect_phone and phone_for >= 0.6
        now = time.time()
        reasons = []
        score = 0
        eye_ratio = 0.0
        mouth_ratio = 0.0
        perclos = 0.0
        down = None
        head_tilt = None
        yaw = None
        face_found = result.multi_face_landmarks is not None
        calibration_remaining = None

        if face_found:
            lm = result.multi_face_landmarks[0].landmark
            eye_ratio = (
                ear(lm, LEFT_EYE, width, height)
                + ear(lm, RIGHT_EYE, width, height)
            ) / 2
            mouth_ratio = mar(lm, width, height)
            down = head_down_ratio(lm)
            yaw = yaw_ratio(lm)
            if self.down_base is not None:
                head_tilt = down - self.down_base
            self.no_face_timer.update(False)

            if self.ear_threshold is None:
                self.calibration_ears.append(eye_ratio)
                self.calibration_down.append(down)
                calibration_remaining = max(
                    0,
                    self.calibration_seconds - (now - self.calibration_start),
                )
                cv2.putText(
                    frame,
                    f"Calibrating... look at the road ({calibration_remaining:0.0f}s)",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 0),
                    2,
                )
                if calibration_remaining <= 0:
                    self.ear_threshold = self.ear_factor * float(
                        np.median(self.calibration_ears)
                    )
                    self.down_base = float(np.median(self.calibration_down))
            else:
                closed = eye_ratio < self.ear_threshold
                closed_for = self.closed_timer.update(closed)
                yawn_for = self.yawn_timer.update(
                    mouth_ratio > self.mar_threshold
                )
                down_for = self.down_timer.update(
                    down > self.down_base + self.head_drop_threshold
                )
                away_for = self.away_timer.update(
                    yaw < 0.3 or yaw > 0.7
                )

                self.closed_history.append((now, 1 if closed else 0))
                while (
                    self.closed_history
                    and now - self.closed_history[0][0]
                    > self.perclos_window
                ):
                    self.closed_history.popleft()
                perclos = sum(v for _, v in self.closed_history) / max(
                    1, len(self.closed_history)
                )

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
            absent = self.no_face_timer.update(True)
            if absent > 2.0:
                score += 50
                reasons.append("no face")

        if phone_warning:
            score += 40
            reasons.append("phone detected")
            cv2.rectangle(frame, (0, 0), (width - 1, height - 1), (0, 0, 255), 8)
            cv2.putText(
                frame,
                "PHONE WARNING: Put the phone away",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )

        score = int(min(100, score))
        if score < 20:
            state, color = "NORMAL", (0, 200, 0)
        elif score < 40:
            state, color = "CAUTION", (0, 215, 255)
        elif score < 70:
            state, color = "WARNING", (0, 140, 255)
        else:
            state, color = "CRITICAL", (0, 0, 255)

        state_changed = state != self.last_state
        event_changed = (
            state_changed or phone_warning != self.last_phone_warning
        )
        self.last_state = state
        self.last_phone_warning = phone_warning
        return {
            "frame": frame,
            "state": state,
            "color": color,
            "score": score,
            "reasons": reasons,
            "ear": eye_ratio,
            "mar": mouth_ratio,
            "perclos": perclos,
            "head_down": down,
            "head_tilt": head_tilt,
            "yaw": yaw,
            "face_found": face_found,
            "calibrated": self.ear_threshold is not None,
            "calibration_remaining": calibration_remaining,
            "state_changed": state_changed,
            "phone_warning": phone_warning,
            "event_changed": event_changed,
        }

    def close(self):
        self.face_mesh.close()
        self.phone_detector.close()
