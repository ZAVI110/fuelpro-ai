import argparse
import json
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Train Ultralytics YOLO for vehicle or Pakistani plate detection")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--model", type=str, default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--project", type=str, default="models/runs")
    parser.add_argument("--name", type=str, default="fuelpro_yolo_run")
    args = parser.parse_args()

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )
    metrics_dict = {}
    if hasattr(results, "results_dict") and results.results_dict:
        metrics_dict = {k: float(v) for k, v in results.results_dict.items() if isinstance(v, (int, float))}

    out_summary = Path(args.project) / args.name / "real_metrics.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(metrics_dict, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
