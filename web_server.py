import csv
import json
import os
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from src.monitor import DrowsinessMonitor


HOST = "127.0.0.1"
PORT = 8765
LOG_FILE = os.path.join("outputs", "events.csv")
MAX_FRAME_BYTES = 2_000_000
ALLOWED_ORIGINS = {
    "http://localhost:5173",
    "http://127.0.0.1:5173",
}

os.makedirs("outputs", exist_ok=True)
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow(["timestamp", "state", "score", "reason"])

monitor = DrowsinessMonitor()
monitor_lock = threading.Lock()
latest_result = {
    "state": "NORMAL",
    "score": 0,
    "reasons": [],
    "ear": 0.0,
    "mar": 0.0,
    "perclos": 0.0,
    "head_down": None,
    "head_tilt": None,
    "yaw": None,
    "face_found": False,
    "calibrated": False,
    "phone_warning": False,
    "calibration_remaining": None,
}
phone_detection_enabled = True


def _event_payload(result):
    return {
        "state": result["state"],
        "score": result["score"],
        "reasons": result["reasons"],
        "ear": result["ear"],
        "mar": result["mar"],
        "perclos": result["perclos"],
        "head_down": result["head_down"],
        "head_tilt": result["head_tilt"],
        "yaw": result["yaw"],
        "face_found": result["face_found"],
        "calibrated": result["calibrated"],
        "phone_warning": result["phone_warning"],
        "calibration_remaining": result["calibration_remaining"],
    }


class MonitorHandler(BaseHTTPRequestHandler):
    def end_headers(self):
        origin = self.headers.get("Origin")
        if origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path == "/api/health":
            with monitor_lock:
                result = dict(latest_result)
            self._send_json(200, {"status": "ready", "result": result})
            return

        if self.path == "/api/events":
            if not os.path.exists(LOG_FILE):
                self._send_json(200, {"events": []})
                return
            with open(LOG_FILE, "r", newline="", encoding="utf-8") as file:
                events = list(csv.DictReader(file))[-30:][::-1]
            self._send_json(200, {"events": events})
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path == "/api/frame":
            self._process_frame()
            return
        if self.path == "/api/settings":
            self._update_settings()
            return
        if self.path == "/api/calibrate":
            with monitor_lock:
                monitor.reset_calibration()
            self._send_json(200, {"status": "calibrating"})
            return
        self._send_json(404, {"error": "Not found"})

    def _process_frame(self):
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0 or content_length > MAX_FRAME_BYTES:
            self._send_json(400, {"error": "Invalid camera frame size"})
            return

        encoded = self.rfile.read(content_length)
        frame = cv2.imdecode(
            np.frombuffer(encoded, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if frame is None:
            self._send_json(400, {"error": "Could not decode camera frame"})
            return

        with monitor_lock:
            result = monitor.update(
                frame,
                detect_phone=phone_detection_enabled,
            )
            latest_result.update(_event_payload(result))
            if result["event_changed"]:
                with open(LOG_FILE, "a", newline="", encoding="utf-8") as file:
                    csv.writer(file).writerow(
                        [
                            datetime.now().isoformat(timespec="seconds"),
                            result["state"],
                            result["score"],
                            ", ".join(result["reasons"]),
                        ]
                    )

        self._send_json(200, latest_result)

    def _update_settings(self):
        global phone_detection_enabled

        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0 or content_length > 10_000:
            self._send_json(400, {"error": "Invalid settings payload"})
            return
        try:
            settings = json.loads(self.rfile.read(content_length))
            mar_threshold = float(settings["mar_threshold"])
            head_threshold = float(settings["head_threshold"])
            phone_enabled = settings["phone_detection"]
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "Invalid settings values"})
            return

        if not 0.3 <= mar_threshold <= 1.2:
            self._send_json(400, {"error": "Yawn threshold must be 0.3–1.2"})
            return
        if not 0.02 <= head_threshold <= 0.15:
            self._send_json(400, {"error": "Head threshold must be 0.02–0.15"})
            return
        if not isinstance(phone_enabled, bool):
            self._send_json(400, {"error": "Phone detection must be boolean"})
            return

        with monitor_lock:
            monitor.mar_threshold = mar_threshold
            monitor.head_drop_threshold = head_threshold
            phone_detection_enabled = phone_enabled
        self._send_json(200, {"status": "updated"})

    def _send_json(self, status_code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format_string, *args):
        print(f"{self.address_string()} - {format_string % args}")


def main():
    server = ThreadingHTTPServer((HOST, PORT), MonitorHandler)
    print(f"Driver monitor API listening at http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping driver monitor API...")
    finally:
        server.server_close()
        monitor.close()


if __name__ == "__main__":
    main()
