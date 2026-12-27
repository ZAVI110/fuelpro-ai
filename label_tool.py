from pathlib import Path
import cv2

BASE_DIR = Path(__file__).resolve().parent
FRAMES_DIR = BASE_DIR / "input_frames"

CLASS_NAMES = {0: "car", 1: "person", 2: "fuel_unit_zone"}
CLASS_COLORS = {
    0: (0, 200, 255),
    1: (255, 140, 60),
    2: (60, 220, 120),
}


def main() -> None:
    files = sorted(
        [p for p in FRAMES_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}],
        key=lambda p: p.name,
    )
    if not files:
        print("No images in input_frames")
        return

    current_cls = 0
    all_results: dict[str, list[tuple[int, list[int]]]] = {}

    for img_path in files:
        orig = cv2.imread(str(img_path))
        if orig is None:
            continue
        h, w = orig.shape[:2]
        scale = min(1.0, 1280.0 / max(w, 1), 760.0 / max(h, 1))
        disp_w, disp_h = max(1, int(w * scale)), max(1, int(h * scale))

        boxes: list[tuple[int, list[int]]] = []
        drag_start: tuple[int, int] | None = None
        drag_curr: tuple[int, int] | None = None
        win = f"Label {img_path.name} [0:car 1:person 2:zone u:undo n:next]"

        def on_mouse(event, x, y, flags, param):
            nonlocal drag_start, drag_curr
            ox = max(0, min(w - 1, int(x / scale)))
            oy = max(0, min(h - 1, int(y / scale)))
            if event == cv2.EVENT_LBUTTONDOWN:
                drag_start = (ox, oy)
                drag_curr = (ox, oy)
            elif event == cv2.EVENT_MOUSEMOVE and drag_start is not None:
                drag_curr = (ox, oy)
            elif event == cv2.EVENT_LBUTTONUP and drag_start is not None:
                x1, y1 = min(drag_start[0], ox), min(drag_start[1], oy)
                x2, y2 = max(drag_start[0], ox), max(drag_start[1], oy)
                drag_start = None
                drag_curr = None
                if (x2 - x1) >= 8 and (y2 - y1) >= 8:
                    boxes.append((current_cls, [x1, y1, x2, y2]))

        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, disp_w, disp_h)
        cv2.setMouseCallback(win, on_mouse)

        while True:
            canvas = orig.copy()
            for cid, (bx1, by1, bx2, by2) in boxes:
                col = CLASS_COLORS[cid]
                cv2.rectangle(canvas, (bx1, by1), (bx2, by2), col, 2)
                cv2.putText(canvas, CLASS_NAMES[cid], (bx1, max(18, by1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

            if drag_start and drag_curr:
                dx1, dy1 = min(drag_start[0], drag_curr[0]), min(drag_start[1], drag_curr[1])
                dx2, dy2 = max(drag_start[0], drag_curr[0]), max(drag_start[1], drag_curr[1])
                cv2.rectangle(canvas, (dx1, dy1), (dx2, dy2), CLASS_COLORS[current_cls], 2)

            hud = f"Active Class: {current_cls} ({CLASS_NAMES[current_cls]}) | Boxes: {len(boxes)} | [0/1/2] class, [u] undo, [n] next"
            cv2.putText(canvas, hud, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

            shown = cv2.resize(canvas, (disp_w, disp_h)) if scale < 1.0 else canvas
            cv2.imshow(win, shown)
            key = cv2.waitKey(20) & 0xFF

            if key == ord("0"):
                current_cls = 0
            elif key == ord("1"):
                current_cls = 1
            elif key == ord("2"):
                current_cls = 2
            elif key == ord("u") and boxes:
                boxes.pop()
            elif key in (ord("n"), 13, 32):  # n, Enter, or Space
                break

        cv2.destroyWindow(win)
        all_results[img_path.name] = boxes

    cv2.destroyAllWindows()
    print("\nANNOTATIONS = {")
    for fname, b_list in all_results.items():
        print(f'    "{fname}": [')
        for cid, coords in b_list:
            print(f"        ({cid}, {coords}),")
        print("    ],")
    print("}")


if __name__ == "__main__":
    main()
