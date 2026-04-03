import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_CSV = PROJECT_ROOT / "artifacts" / "yolo_runs" / "bird_drone_detector" / "results.csv"
OUTPUT_JSON = PROJECT_ROOT / "artifacts" / "metrics" / "yolo_detection_metrics.json"


def main():
    if not RESULTS_CSV.exists():
        raise SystemExit("YOLO results.csv not found. Run detection training first.")
    df = pd.read_csv(RESULTS_CSV)
    row = df.iloc[-1]
    metrics = {
        "model_name": "yolov8n",
        "precision": float(row["metrics/precision(B)"]),
        "recall": float(row["metrics/recall(B)"]),
        "mAP50": float(row["metrics/mAP50(B)"]),
        "mAP50_95": float(row["metrics/mAP50-95(B)"]),
        "epoch": int(row["epoch"]),
        "training_time_seconds": float(row["time"]),
    }
    OUTPUT_JSON.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved detection metrics to {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
