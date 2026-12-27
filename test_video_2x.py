from pathlib import Path
import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

# Leave as None to auto-find the newest best.pt inside runs/,
# or set to a Path like BASE_DIR / "runs" / "detect" / "vehicle_det" / "weights" / "best.pt"
MANUAL_MODEL_PATH = None

# Put your sample video in the project root as test_video.mp4, or change the filename here
VIDEO_PATH = BASE_DIR / "clip2.mp4"
SPEED_MULTIPLIER = 2.0
IMG_SIZE = 480      # Lighter on CPU than 640
CONF_THRES = 0.25


def find_weights() -> Path:
    if MANUAL_MODEL_PATH is not None:
        p = Path(MANUAL_MODEL_PATH)
        if not p.exists():
            raise FileNotFoundError(f"Manual model not found: {p}")
        return p

    runs_dir = BASE_DIR / "runs"
    if not runs_dir.exists():
        raise FileNotFoundError(
            f"No 'runs' folder found at {runs_dir}. Run a training script first to generate best.pt."
        )

    candidates = sorted(
        runs_dir.rglob("best.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No best.pt weights found inside {runs_dir}. Run training first."
        )

    return candidates[0]


def main() -> None:
    model_path = find_weights()
    print("Using model weights:", model_path)

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Sample video not found at: {VIDEO_PATH}\n"
            f"Place a video file at '{VIDEO_PATH}' or update VIDEO_PATH in test_video_2x.py."
        )

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    # 2x frame step + display delay for 2x playback
    stride = max(1, int(round(SPEED_MULTIPLIER)))
    target_fps = max(1.0, fps * SPEED_MULTIPLIER)
    delay_ms = max(1, int(1000 / target_fps))

    model = YOLO(str(model_path))

    results = model.predict(
        source=str(VIDEO_PATH),
        stream=True,
        imgsz=IMG_SIZE,
        conf=CONF_THRES,
        vid_stride=stride,
        verbose=False,
    )

    win_name = "FuelPro AI - 2x Video Test (Press Q to quit)"
    for result in results:
        annotated = result.plot(labels=True, conf=True)
        cv2.imshow(win_name, annotated)
        if (cv2.waitKey(delay_ms) & 0xFF) == ord("q"):
            break

    cv2.destroyAllWindows()
    print("Finished video playback.")


if __name__ == "__main__":
    main()

