# RoadGuard Driver Monitor

RoadGuard is a local driver-attention monitoring prototype. The React dashboard
shows the live camera preview, risk signals, event history, and a 3D pose view.
Video frames are sent to the Python monitor on this computer only.

## Run the React dashboard on Windows

Install the Python dependencies and Node.js first. Then open two Command Prompt
windows in the project folder.

In the first window, download the phone-detection model once, then start the
Python API:

```cmd
venv\Scripts\python.exe scripts\download_phone_model.py
venv\Scripts\python.exe web_server.py
```

In the second window, install the frontend packages once and start Vite:

```cmd
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173), allow camera access, and
select **Start monitoring**. Keep the Python API window open while monitoring.

The original Tkinter dashboard remains available with
`venv\Scripts\python.exe dashboard.py`.
