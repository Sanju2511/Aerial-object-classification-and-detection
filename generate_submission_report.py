import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
METRICS_DIR = PROJECT_ROOT / "artifacts" / "metrics"
REPORT_PATH = PROJECT_ROOT / "artifacts" / "Aerial_Object_Classification_Model_Report.md"
DETECTION_METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics" / "yolo_detection_metrics.json"


def load_metrics():
    metrics_files = sorted(METRICS_DIR.glob("*_metrics.json"))
    rows = []
    for path in metrics_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        if "f1_weighted" in data:
            rows.append(data)
    return rows


def build_report(metrics_rows):
    best_model = max(metrics_rows, key=lambda row: row["f1_weighted"])
    detection_metrics = None
    if DETECTION_METRICS_PATH.exists():
        detection_metrics = json.loads(DETECTION_METRICS_PATH.read_text(encoding="utf-8"))
    lines = [
        "# Aerial Object Classification Model Report",
        "",
        "## Domain Introduction",
        "Aerial surveillance systems need to distinguish birds from drones to reduce false alarms in airports, defense zones, and wildlife monitoring systems.",
        "A reliable classifier helps route potential intrusions for faster human review while avoiding unnecessary escalation caused by harmless bird movement.",
        "",
        "## Project Introduction",
        "This project builds an end-to-end deep learning workflow for binary image classification on aerial imagery using Bird and Drone classes.",
        "The repository includes data preparation, model training, evaluation, artifact saving, and a Streamlit prediction app.",
        "",
        "## Objective",
        "The objective is to classify aerial objects accurately and compare a custom CNN with a transfer-learning-based architecture to select the most deployment-ready model.",
        "The selected model should balance generalization quality, training efficiency, and usability in an interactive inference app.",
        "",
        "## Data Preprocessing",
        "Images were resized to 224x224, normalized with ImageNet statistics, and organized using folder-based train, validation, and test splits.",
        "Data augmentation included horizontal flips, small rotations, and color jitter to improve robustness to aerial viewpoint and lighting changes.",
        "",
        "## EDA Findings",
        "The dataset is nearly balanced across Bird and Drone classes, so no heavy imbalance correction was required.",
        "Separate train, validation, and test folders reduce leakage risk and support honest model comparison.",
        "",
        "## Feature Engineering",
        "No manual tabular feature engineering was used because the models learn visual features directly from pixels.",
        "Instead, augmentation acted as representation engineering by exposing the models to realistic spatial and brightness variation.",
        "",
        "## Statistical Significance / Validation Logic",
        "A dedicated validation split and a final untouched test split were used to compare models consistently.",
        "Weighted precision, recall, and F1-score were selected to measure performance robustly across both classes.",
        "",
        "## Models Used",
        "1. Custom CNN: chosen as a lightweight baseline that learns task-specific visual patterns from scratch.",
        "2. MobileNetV3-Small: chosen as an efficient deployment-friendly transfer-learning model suitable for real-time applications.",
        "",
        "## Evaluation Metric Choice",
        "Weighted F1-score was treated as the primary comparison metric because it balances precision and recall while remaining stable under mild class imbalance.",
        "Accuracy was retained as a supporting metric for easy business communication.",
        "",
        "## Final Model Selection",
        f"The best final model is `{best_model['model_name']}` with weighted F1-score `{best_model['f1_weighted']:.4f}` and accuracy `{best_model['accuracy']:.4f}`.",
        "It was selected because it produced the strongest balance between classification quality and deployment practicality on the held-out test set.",
        "",
        "## Model Comparison",
        "",
        "| Model | Accuracy | Precision | Recall | Weighted F1 | Best Epoch | Training Time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in sorted(metrics_rows, key=lambda record: record["f1_weighted"], reverse=True):
        lines.append(
            f"| {row['model_name']} | {row['accuracy']:.4f} | {row['precision_weighted']:.4f} | {row['recall_weighted']:.4f} | {row['f1_weighted']:.4f} | {row['best_epoch']} | {row['training_time_seconds']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Conclusion",
            "The project demonstrates that aerial object classification can be packaged as a clean, reproducible deep learning workflow with deployable inference support.",
            "The final model provides a strong starting point for surveillance-focused decision support where quick separation of birds and drones matters.",
            "",
            "## Deployment Safeguard",
            "A confidence-based safeguard was added to the Streamlit app so low-confidence classification outputs are flagged as uncertain instead of being presented as fully reliable decisions.",
            "This is especially useful for difficult silhouette-against-sky images where even the best classifier can still struggle.",
            "",
            "## Business Suggestion / Solution",
            "Deploy the selected model as a first-stage screening tool in restricted airspace monitoring workflows to reduce manual review volume and speed up alert prioritization.",
            "For production use, extend the system with the optional object-detection pipeline so operators can see localized evidence, not only image-level predictions.",
        ]
    )

    if detection_metrics:
        lines.extend(
            [
                "",
                "## Optional YOLOv8 Detection",
                f"A lightweight `yolov8n` detector was also trained for 1 epoch on CPU as an optional extension to localize birds and drones in aerial scenes.",
                f"It achieved precision `{detection_metrics['precision']:.4f}`, recall `{detection_metrics['recall']:.4f}`, mAP50 `{detection_metrics['mAP50']:.4f}`, and mAP50-95 `{detection_metrics['mAP50_95']:.4f}`.",
            ]
        )
    return "\n".join(lines) + "\n"


def main():
    metrics_rows = load_metrics()
    if not metrics_rows:
        raise SystemExit("No metrics files found. Run training first.")
    REPORT_PATH.write_text(build_report(metrics_rows), encoding="utf-8")
    print(f"Saved report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
