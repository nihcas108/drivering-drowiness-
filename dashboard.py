import csv
import os
import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
import sounddevice as sd
from PIL import Image, ImageTk

from src.monitor import DrowsinessMonitor


LOG_FILE = os.path.join("outputs", "events.csv")
SAMPLE_RATE = 44100
os.makedirs("outputs", exist_ok=True)


def _alarm_tone(frequencies):
    segments = []
    tone_length = int(SAMPLE_RATE * 0.24)
    silence = np.zeros(int(SAMPLE_RATE * 0.08), dtype=np.float32)
    fade_length = int(SAMPLE_RATE * 0.01)
    fade_in = np.linspace(0, 1, fade_length, dtype=np.float32)
    fade_out = fade_in[::-1]

    for index, frequency in enumerate(frequencies):
        samples = np.arange(tone_length, dtype=np.float32) / SAMPLE_RATE
        tone = (0.65 * np.sin(2 * np.pi * frequency * samples)).astype(
            np.float32
        )
        tone[:fade_length] *= fade_in
        tone[-fade_length:] *= fade_out
        segments.append(tone)
        if index < len(frequencies) - 1:
            segments.append(silence)

    return np.concatenate(segments)


class DriverDashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Driver Drowsiness Monitor")
        self.geometry("1100x700")
        self.configure(bg="#111827")

        self.camera = None
        self.monitor = DrowsinessMonitor()
        self.running = False
        self.photo = None
        self.last_beep = 0
        self.warning_tone = _alarm_tone((880, 1100))
        self.critical_tone = _alarm_tone((1320, 990, 1320))
        self.alarm_enabled = tk.BooleanVar(value=True)
        self.audio_status = tk.StringVar(value="Audio alarm enabled")
        self.phone_alert_enabled = tk.BooleanVar(value=True)
        self.mar_threshold = tk.DoubleVar(value=0.60)
        self.head_threshold = tk.DoubleVar(value=0.07)
        self.calibration_seconds = tk.IntVar(value=5)

        self._build_ui()
        self._ensure_log()
        self._refresh_history()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background="#111827")
        style.configure("TLabel", background="#111827", foreground="#F9FAFB")
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))
        style.configure("Metric.TLabel", font=("Segoe UI", 12, "bold"))
        style.configure("TButton", padding=8)

        header = ttk.Frame(self)
        header.pack(fill="x", padx=16, pady=(14, 8))
        ttk.Label(header, text="Driver Drowsiness Monitor", style="Title.TLabel").pack(
            side="left"
        )
        ttk.Button(header, text="Test Alarm", command=self.test_alarm).pack(
            side="right", padx=(8, 0)
        )
        ttk.Button(header, text="Start Camera", command=self.start_camera).pack(
            side="right", padx=(8, 0)
        )
        ttk.Button(header, text="Stop", command=self.stop_camera).pack(side="right")
        ttk.Button(header, text="Recalibrate", command=self.recalibrate).pack(
            side="right", padx=(0, 8)
        )

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=16, pady=8)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.video = tk.Label(
            left,
            text="Camera stopped",
            bg="#0B1220",
            fg="#9CA3AF",
            anchor="center",
        )
        self.video.pack(fill="both", expand=True)

        status = ttk.Frame(left)
        status.pack(fill="x", pady=(8, 0))
        self.state_label = ttk.Label(status, text="STATE: NORMAL", style="Metric.TLabel")
        self.state_label.pack(side="left")
        self.risk_label = ttk.Label(status, text="Risk: 0%", style="Metric.TLabel")
        self.risk_label.pack(side="right")

        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")

        settings = ttk.LabelFrame(right, text="Detection Settings", padding=10)
        settings.pack(fill="x")
        self._setting(settings, "Yawn threshold", self.mar_threshold, 0.3, 1.2)
        self._setting(settings, "Head drop threshold", self.head_threshold, 0.02, 0.15)
        calibration = ttk.Frame(settings)
        calibration.pack(fill="x", pady=3)
        ttk.Label(calibration, text="Calibration seconds").pack(side="left")
        ttk.Spinbox(
            calibration,
            from_=3,
            to=10,
            textvariable=self.calibration_seconds,
            width=5,
        ).pack(side="right")
        ttk.Checkbutton(
            settings,
            text="Enable warning sound",
            variable=self.alarm_enabled,
            command=self._update_audio_status,
        ).pack(anchor="w", pady=(8, 0))
        ttk.Label(settings, textvariable=self.audio_status).pack(anchor="w", pady=(2, 0))
        ttk.Checkbutton(
            settings,
            text="Enable phone-use warning",
            variable=self.phone_alert_enabled,
        ).pack(anchor="w", pady=(4, 0))

        metrics = ttk.LabelFrame(right, text="Live Metrics", padding=10)
        metrics.pack(fill="x", pady=8)
        self.ear_label = ttk.Label(metrics, text="EAR: 0.00")
        self.ear_label.pack(anchor="w")
        self.mar_label = ttk.Label(metrics, text="MAR: 0.00")
        self.mar_label.pack(anchor="w")
        self.perclos_label = ttk.Label(metrics, text="PERCLOS: 0%")
        self.perclos_label.pack(anchor="w")

        history = ttk.LabelFrame(right, text="Recent Events", padding=8)
        history.pack(fill="both", expand=True)
        columns = ("time", "state", "score", "reason")
        self.events = ttk.Treeview(history, columns=columns, show="headings", height=12)
        for name, text, width in (
            ("time", "Time", 110),
            ("state", "State", 75),
            ("score", "Score", 55),
            ("reason", "Reason", 120),
        ):
            self.events.heading(name, text=text)
            self.events.column(name, width=width, anchor="w")
        self.events.pack(fill="both", expand=True)

    def _setting(self, parent, label, variable, from_, to):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text=label).pack(side="left")
        ttk.Scale(
            row,
            from_=from_,
            to=to,
            variable=variable,
        ).pack(side="right", fill="x", expand=True, padx=(8, 0))

    def _ensure_log(self):
        if not os.path.exists(LOG_FILE):
            with open(LOG_FILE, "w", newline="", encoding="utf-8") as file:
                csv.writer(file).writerow(
                    ["timestamp", "state", "score", "reason"]
                )

    def _refresh_history(self):
        for item in self.events.get_children():
            self.events.delete(item)
        if not os.path.exists(LOG_FILE):
            return
        with open(LOG_FILE, "r", newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        for row in rows[-25:][::-1]:
            timestamp = row["timestamp"].replace("T", " ")[-14:]
            self.events.insert(
                "",
                "end",
                values=(
                    timestamp,
                    row["state"],
                    row["score"],
                    row["reason"],
                ),
            )

    def recalibrate(self):
        self.monitor.calibration_seconds = self.calibration_seconds.get()
        self.monitor.reset_calibration()

    def _update_audio_status(self):
        status = "Audio alarm enabled" if self.alarm_enabled.get() else "Audio alarm disabled"
        self.audio_status.set(status)

    def test_alarm(self):
        if not self.alarm_enabled.get():
            self.audio_status.set("Enable warning sound to test it")
            return
        self._play_alarm("WARNING")

    def _play_alarm(self, state):
        tone = self.critical_tone if state == "CRITICAL" else self.warning_tone
        try:
            sd.play(tone, samplerate=SAMPLE_RATE, blocking=False)
        except sd.PortAudioError as exc:
            self.audio_status.set(f"Audio output error: {exc}")
            return
        self.audio_status.set("Alarm sound sent to the default speakers")

    def start_camera(self):
        if self.running:
            return
        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            self.camera = None
            self.video.configure(text="Could not open the webcam")
            return
        self.running = True
        self._frame_loop()

    def stop_camera(self):
        self.running = False
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.video.configure(image="", text="Camera stopped")

    def _frame_loop(self):
        if not self.running or self.camera is None:
            return
        ok, frame = self.camera.read()
        if not ok:
            self.stop_camera()
            self.video.configure(text="Could not read a camera frame")
            return

        self.monitor.mar_threshold = self.mar_threshold.get()
        self.monitor.head_drop_threshold = self.head_threshold.get()
        result = self.monitor.update(
            frame,
            detect_phone=self.phone_alert_enabled.get(),
        )
        frame = result["frame"]

        if result["event_changed"]:
            self._log_event(result)
            self._refresh_history()

        if (
            self.alarm_enabled.get()
            and result["state"] in ("WARNING", "CRITICAL")
            and time.time() - self.last_beep > 1.0
        ):
            self.last_beep = time.time()
            self._play_alarm(result["state"])

        state_color = "#22C55E"
        if result["state"] == "CAUTION":
            state_color = "#FACC15"
        elif result["state"] == "WARNING":
            state_color = "#FB923C"
        elif result["state"] == "CRITICAL":
            state_color = "#EF4444"

        state_text = f"STATE: {result['state']}"
        if result["phone_warning"]:
            state_text += " | PHONE WARNING"
        self.state_label.configure(
            text=state_text,
            foreground=state_color,
        )
        self.risk_label.configure(text=f"Risk: {result['score']}%")
        self.ear_label.configure(text=f"EAR: {result['ear']:.2f}")
        self.mar_label.configure(text=f"MAR: {result['mar']:.2f}")
        self.perclos_label.configure(
            text=f"PERCLOS: {result['perclos'] * 100:.0f}%"
        )

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        image.thumbnail((760, 520))
        self.photo = ImageTk.PhotoImage(image)
        self.video.configure(image=self.photo, text="")
        self.after(15, self._frame_loop)

    def _log_event(self, result):
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                [
                    time.strftime("%Y-%m-%dT%H:%M:%S"),
                    result["state"],
                    result["score"],
                    ", ".join(result["reasons"]),
                ]
            )

    def _on_close(self):
        self.stop_camera()
        self.monitor.close()
        self.destroy()


def main():
    app = DriverDashboard()
    app.mainloop()


if __name__ == "__main__":
    main()
