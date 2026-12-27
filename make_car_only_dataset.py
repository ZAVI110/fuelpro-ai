from pathlib import Path
import shutil
import yaml

SRC_DIR = Path("cars_detection_v1")
DST_DIR = Path("car_only_dataset")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def convert_label_file(src_lbl: Path, dst_lbl: Path) -> int:
    converted_boxes = 0
    out_lines: list[str] = []

    if src_lbl.exists():
        for raw_line in src_lbl.read_text(encoding="utf-8").splitlines():
            parts = raw_line.strip().split()
            # YOLO detection format: class_id x_center y_center width height (plus optional confidence)
            if len(parts) >= 5:
                coords = " ".join(parts[1:5])
                out_lines.append(f"0 {coords}")
                converted_boxes += 1

    dst_lbl.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    return converted_boxes


def main() -> None:
    if not SRC_DIR.exists():
        raise FileNotFoundError(f"Source dataset directory not found: {SRC_DIR.resolve()}")

    total_images = 0
    total_boxes = 0
    found_splits: list[str] = []

    for split in ("train", "valid", "val", "test"):
        split_dir = SRC_DIR / split
        if not split_dir.exists():
            continue

        img_src_dir = split_dir / "images"
        lbl_src_dir = split_dir / "labels"
        if not img_src_dir.exists():
            continue

        found_splits.append(split)
        img_dst_dir = DST_DIR / split / "images"
        lbl_dst_dir = DST_DIR / split / "labels"
        img_dst_dir.mkdir(parents=True, exist_ok=True)
        lbl_dst_dir.mkdir(parents=True, exist_ok=True)

        for img_path in img_src_dir.iterdir():
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            shutil.copy2(img_path, img_dst_dir / img_path.name)
            total_images += 1

            src_lbl = lbl_src_dir / f"{img_path.stem}.txt"
            dst_lbl = lbl_dst_dir / f"{img_path.stem}.txt"
            total_boxes += convert_label_file(src_lbl, dst_lbl)

    if "train" not in found_splits:
        raise RuntimeError(f"No 'train' split found inside {SRC_DIR.resolve()}")

    if (DST_DIR / "valid" / "images").exists():
        val_path = "valid/images"
    elif (DST_DIR / "val" / "images").exists():
        val_path = "val/images"
    else:
        val_path = "train/images"

    data_yaml = {
        "path": str(DST_DIR.resolve()),
        "train": "train/images",
        "val": val_path,
        "nc": 1,
        "names": ["car"],
    }

    if (DST_DIR / "test" / "images").exists():
        data_yaml["test"] = "test/images"

    yaml_out = DST_DIR / "data.yaml"
    yaml_out.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    print(f"Done. Splits processed: {', '.join(found_splits)}")
    print(f"Copied images: {total_images} | Single-class car boxes written: {total_boxes}")
    print(f"Dataset config written to: {yaml_out.resolve()}")


if __name__ == "__main__":
    main()
