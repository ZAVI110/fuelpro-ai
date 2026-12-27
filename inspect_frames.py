from pathlib import Path
import cv2

BASE_DIR = Path(__file__).resolve().parent
FRAMES_DIR = BASE_DIR / "input_frames"
GRIDS_DIR = BASE_DIR / "input_frames_grids"


def main() -> None:
    GRIDS_DIR.mkdir(parents=True, exist_ok=True)
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    search_dir = FRAMES_DIR if any(FRAMES_DIR.iterdir()) else BASE_DIR if FRAMES_DIR.exists() else BASE_DIR
    files = sorted(
        [p for p in search_dir.iterdir() if p.is_file() and p.suffix.lower() in exts],
        key=lambda p: p.name,
    )
    if not files:
        print(f"No image files found in {FRAMES_DIR} or {BASE_DIR}.")
        return

    print(f"Reading images from: {search_dir}")
    for img_path in files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        print(f"{img_path.name}: {w}x{h}")

        grid = img.copy()
        step_x = max(50, w // 4)
        step_y = max(50, h // 4)
        for x in range(0, w, step_x):
            cv2.line(grid, (x, 0), (x, h), (0, 255, 255), 1)
            cv2.putText(grid, str(x), (x + 3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        for y in range(0, h, step_y):
            cv2.line(grid, (0, y), (w, y), (0, 255, 255), 1)
            cv2.putText(grid, str(y), (3, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        cv2.imwrite(str(GRIDS_DIR / f"grid_{img_path.name}"), grid)


if __name__ == "__main__":
    main()
