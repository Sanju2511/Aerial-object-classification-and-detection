import argparse
from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_YAML = PROJECT_ROOT / "object_detection_Dataset" / "data.yaml"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "yolo_runs"


def parse_args():
    parser = argparse.ArgumentParser(description="Train a YOLOv8 detector for birds vs drones.")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=16)
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.model)
    results = model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(OUTPUT_DIR),
        name="bird_drone_detector",
        exist_ok=True,
        device="cpu",
        pretrained=True,
        verbose=True,
    )
    print(results)


if __name__ == "__main__":
    main()
