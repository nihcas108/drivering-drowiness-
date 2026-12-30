import hashlib
import os
from pathlib import Path
from urllib.request import urlopen


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/object_detector/"
    "efficientdet_lite0/float16/1/efficientdet_lite0.tflite"
)
MODEL_SHA256 = "4b59100025bea1235a84c1038879a6cccc9f6c49f5e41144e91e74d99e780993"
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "efficientdet_lite0.tflite"
)


def main():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.is_file():
        existing_hash = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
        if existing_hash == MODEL_SHA256:
            print(f"Phone detector model is already ready: {MODEL_PATH}")
            return

    temporary_path = MODEL_PATH.with_suffix(".tflite.download")
    try:
        digest = hashlib.sha256()
        with urlopen(MODEL_URL, timeout=60) as response:
            with temporary_path.open("wb") as model_file:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    model_file.write(chunk)
                    digest.update(chunk)
        if digest.hexdigest() != MODEL_SHA256:
            raise RuntimeError("Downloaded phone detector model checksum mismatch.")
        os.replace(temporary_path, MODEL_PATH)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    print(f"Phone detector model downloaded: {MODEL_PATH}")


if __name__ == "__main__":
    main()
