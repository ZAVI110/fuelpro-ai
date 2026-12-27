from ultralytics import YOLO


def main() -> None:
    vehicle_model = YOLO("yolov8n.pt")
    vehicle_model.train(
        data=r"datasets\cars_pakistan\data.yaml",
        epochs=5,
        imgsz=640,
        project=r"runs\fuelpro",
        name="vehicle_det_check",
    )

    plate_model = YOLO("yolov8n.pt")
    plate_model.train(
        data=r"datasets\plates\data.yaml",
        epochs=5,
        imgsz=640,
        project=r"runs\fuelpro",
        name="plate_det_check",
    )


if __name__ == "__main__":
    main()
