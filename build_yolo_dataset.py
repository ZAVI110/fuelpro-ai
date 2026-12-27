from pathlib import Path
import shutil
import cv2

BASE_DIR = Path(__file__).resolve().parent
FRAMES_DIR = BASE_DIR / "input_frames"
OUT_DIR = BASE_DIR / "fuelpro_yolo_dataset"

# Class IDs: 0 = car, 1 = person, 2 = fuel_unit_zone
ANNOTATIONS: dict[str, list[tuple[int, list[int]]]] = {
    "1.png": [
        (0, [540, 438, 776, 1014]),
        (0, [956, 376, 1274, 857]),
        (0, [876, 178, 1116, 365]),
        (1, [589, 425, 638, 493]),
        (1, [783, 405, 859, 593]),
        (1, [893, 333, 983, 526]),
        (1, [996, 308, 1073, 395]),
        (1, [1120, 272, 1186, 462]),
        (2, [603, 429, 1231, 882]),
    ],
    "2.png": [
        (0, [589, 471, 757, 973]),
        (2, [620, 409, 1263, 930]),
        (1, [746, 435, 850, 622]),
        (1, [612, 412, 666, 469]),
        (1, [1129, 259, 1224, 482]),
        (1, [904, 318, 977, 492]),
        (0, [916, 175, 1111, 386]),
        (0, [987, 366, 1234, 860]),
    ],
    "3.png": [
        (2, [618, 385, 1317, 939]),
        (1, [609, 409, 673, 483]),
        (1, [769, 391, 857, 608]),
        (1, [927, 332, 1007, 530]),
        (1, [980, 264, 1036, 361]),
        (1, [1059, 244, 1120, 348]),
        (0, [566, 483, 785, 939]),
        (0, [984, 399, 1303, 933]),
    ],
    "4.png": [
        (0, [964, 342, 1351, 887]),
        (0, [598, 493, 795, 899]),
        (0, [666, 238, 815, 455]),
        (2, [600, 391, 1384, 899]),
        (1, [603, 405, 658, 471]),
        (1, [766, 425, 854, 600]),
        (1, [909, 333, 963, 505]),
        (1, [936, 272, 992, 418]),
        (1, [994, 271, 1047, 392]),
    ],
    "5.png": [
        (2, [9, 87, 279, 558]),
        (1, [168, 106, 235, 272]),
        (1, [167, 43, 229, 218]),
        (1, [217, 55, 265, 199]),
    ],
    "6.png": [
        (2, [695, 388, 1234, 819]),
        (1, [733, 392, 795, 569]),
        (1, [772, 428, 832, 569]),
    ],
    "7.png": [
        (1, [749, 332, 826, 513]),
        (2, [712, 428, 1200, 1019]),
    ],
}

# Every Nth annotated image goes to val/ (e.g. 5 -> 6 of 7 in train, 1 in val)
VAL_EVERY_N = 5

CLASS_NAMES = {0: "car", 1: "person", 2: "fuel_unit_zone"}
CLASS_COLORS = {
    0: (0, 200, 255),
    1: (255, 140, 60),
    2: (60, 220, 120),
}


def to_yolo_line(cls_id: int, box: list[int], img_w: int, img_h: int) -> str | None:
    x1, y1, x2, y2 = box
    x1 = max(0, min(img_w, int(x1)))
    x2 = max(0, min(img_w, int(x2)))
    y1 = max(0, min(img_h, int(y1)))
    y2 = max(0, min(img_h, int(y2)))

    if x2 <= x1 or y2 <= y1:
        return None

    xc = ((x1 + x2) / 2.0) / img_w
    yc = ((y1 + y2) / 2.0) / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    return f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"


def main() -> None:
    img_train = OUT_DIR / "images" / "train"
    img_val = OUT_DIR / "images" / "val"
    lbl_train = OUT_DIR / "labels" / "train"
    lbl_val = OUT_DIR / "labels" / "val"
    prev_dir = OUT_DIR / "previews"

    for folder in (img_train, img_val, lbl_train, lbl_val, prev_dir):
        folder.mkdir(parents=True, exist_ok=True)

    data_yaml = (
        "path: fuelpro_yolo_dataset\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "nc: 3\n"
        "names:\n"
        "  0: car\n"
        "  1: person\n"
        "  2: fuel_unit_zone\n"
    )
    (OUT_DIR / "data.yaml").write_text(data_yaml, encoding="utf-8")

    processed_count = 0
    for fname, boxes in ANNOTATIONS.items():
        src = FRAMES_DIR / fname
        if not src.exists():
            print(f"Missing in input_frames: {fname}")
            continue

        img = cv2.imread(str(src))
        if img is None:
            print(f"Could not read image: {src}")
            continue

        h, w = img.shape[:2]
        processed_count += 1
        is_val = (VAL_EVERY_N > 1) and (processed_count % VAL_EVERY_N == 0)

        target_img_dir = img_val if is_val else img_train
        target_lbl_dir = lbl_val if is_val else lbl_train
        split_name = "val" if is_val else "train"

        shutil.copy2(src, target_img_dir / fname)

        lines: list[str] = []
        preview = img.copy()

        for cls_id, raw_box in boxes:
            if cls_id not in CLASS_NAMES:
                print(f"Unknown class_id {cls_id} in {fname}, skipping box.")
                continue

            yolo_line = to_yolo_line(cls_id, raw_box, w, h)
            if yolo_line is None:
                print(f"Invalid/empty box {raw_box} in {fname}, skipping.")
                continue

            lines.append(yolo_line)

            x1 = max(0, min(w - 1, int(raw_box[0])))
            y1 = max(0, min(h - 1, int(raw_box[1])))
            x2 = max(0, min(w - 1, int(raw_box[2])))
            y2 = max(0, min(h - 1, int(raw_box[3])))

            color = CLASS_COLORS[cls_id]
            cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                preview,
                CLASS_NAMES[cls_id],
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

        (target_lbl_dir / f"{Path(fname).stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        cv2.imwrite(str(prev_dir / f"preview_{fname}"), preview)
        print(f"[{split_name}] {fname} ({w}x{h}) -> {len(lines)} boxes")

    print(f"Dataset ready at: {OUT_DIR}")


if __name__ == "__main__":
    main()
