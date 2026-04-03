import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
METRICS_DIR = PROJECT_ROOT / "artifacts" / "metrics"


def run_command(command: list[str]) -> None:
    print(f"Running: {' '.join(command)}")
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)


def generate_model_comparison() -> None:
    metrics_files = sorted(METRICS_DIR.glob("*_metrics.json"))
    rows = []
    for metrics_file in metrics_files:
        rows.append(json.loads(metrics_file.read_text(encoding="utf-8")))
    if not rows:
        return

    rows.sort(key=lambda row: row["f1_weighted"], reverse=True)
    output_path = METRICS_DIR / "model_comparison.csv"
    headers = [
        "model_name",
        "accuracy",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "best_epoch",
        "training_time_seconds",
    ]
    with output_path.open("w", encoding="utf-8") as file_obj:
        file_obj.write(",".join(headers) + "\n")
        for row in rows:
            file_obj.write(",".join(str(row.get(header, "")) for header in headers) + "\n")
    print(f"Saved model comparison to {output_path}")


def main() -> None:
    common_prefix = [
        "env",
        "PYTHONPYCACHEPREFIX=/tmp/pycache",
        "MPLCONFIGDIR=/tmp/mpl",
        "XDG_CACHE_HOME=/tmp/xdg-cache",
        "TORCH_HOME=/tmp/torch",
        sys.executable,
        "-m",
        "src.aerial_object_classification.train",
    ]

    run_command(common_prefix + ["--model-name", "custom_cnn", "--epochs", "3", "--batch-size", "64", "--image-size", "128", "--learning-rate", "0.001", "--patience", "2"])
    run_command(common_prefix + ["--model-name", "mobilenet_v3_small", "--epochs", "3", "--batch-size", "64", "--image-size", "160", "--learning-rate", "0.0007", "--patience", "2", "--freeze-backbone", "--fine-tune-epochs", "1", "--fine-tune-lr", "0.0002"])
    generate_model_comparison()


if __name__ == "__main__":
    main()
