from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.aerial_object_classification.inference import predict_image


st.set_page_config(page_title="Aerial Object Classification", page_icon="🛰", layout="centered")

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINTS_DIR = PROJECT_ROOT / "artifacts" / "checkpoints"
METRICS_DIR = PROJECT_ROOT / "artifacts" / "metrics"
YOLO_WEIGHTS = PROJECT_ROOT / "artifacts" / "yolo_runs" / "bird_drone_detector" / "weights" / "best.pt"
UNCERTAINTY_THRESHOLD = 0.75


@st.cache_data
def load_metrics():
    rows = []
    for metrics_path in sorted(METRICS_DIR.glob("*_metrics.json")):
        rows.append(pd.read_json(metrics_path, typ="series").to_dict())
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("f1_weighted", ascending=False).reset_index(drop=True)
    return df


@st.cache_resource
def load_yolo_model():
    if not YOLO_WEIGHTS.exists():
        return None
    from ultralytics import YOLO

    return YOLO(str(YOLO_WEIGHTS))


st.title("Aerial Object Classification & Detection")
st.write(
    "Upload an aerial image to classify whether the object is a bird or a drone. "
    "If YOLOv8 detection weights are available, you can also run bounding-box detection."
)
st.caption(
    f"In the classification tab, predictions below {UNCERTAINTY_THRESHOLD:.0%} confidence are marked as uncertain and should be checked manually."
)

available_models = sorted(CHECKPOINTS_DIR.glob("*.pt"))
if not available_models:
    st.warning("No trained checkpoints were found yet. Run the training scripts first.")
    st.stop()

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

metrics_df = load_metrics()
best_model_name = None
if not metrics_df.empty:
    best_model_name = metrics_df.iloc[0]["model_name"]

model_labels = []
model_lookup = {}
for path in available_models:
    stem = path.stem
    label = stem.replace("_", " ").title()
    if stem == best_model_name:
        label = f"{label} (Final Model)"
    elif stem == "custom_cnn":
        label = f"{label} (Comparison Model)"
    model_labels.append(label)
    model_lookup[label] = path

default_index = 0
if best_model_name is not None:
    for idx, label in enumerate(model_labels):
        if model_lookup[label].stem == best_model_name:
            default_index = idx
            break

selected_label = st.selectbox("Choose a trained classifier", model_labels, index=default_index)

if not metrics_df.empty:
    st.subheader("Saved Model Comparison")
    display_df = metrics_df[["model_name", "accuracy", "precision_weighted", "recall_weighted", "f1_weighted", "training_time_seconds"]]
    st.dataframe(display_df, width="stretch")
    st.caption(
        "Use the final model for submission/demo purposes. "
        "The custom CNN is kept as a baseline comparison and can make visibly weaker predictions."
    )

detection_results_csv = PROJECT_ROOT / "artifacts" / "yolo_runs" / "bird_drone_detector" / "results.csv"
if detection_results_csv.exists():
    detection_df = pd.read_csv(detection_results_csv)
    latest = detection_df.iloc[-1]
    st.subheader("YOLOv8 Detection Summary")
    st.write(
        {
            "precision": round(float(latest["metrics/precision(B)"]), 4),
            "recall": round(float(latest["metrics/recall(B)"]), 4),
            "mAP50": round(float(latest["metrics/mAP50(B)"]), 4),
            "mAP50-95": round(float(latest["metrics/mAP50-95(B)"]), 4),
        }
    )

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    classify_tab, detect_tab = st.tabs(["Classification", "Detection"])

    with classify_tab:
        st.image(image, caption="Uploaded Image", width="stretch")
        predicted_label, confidence, probabilities = predict_image(image, model_lookup[selected_label])
        if confidence < UNCERTAINTY_THRESHOLD:
            st.warning(
                f"Uncertain result: the model leans toward {predicted_label.title()} "
                f"but confidence is only {confidence:.2%}, which is below the {UNCERTAINTY_THRESHOLD:.0%} review threshold."
            )
            st.info("Recommendation: treat this as a manual-review case instead of a final automatic decision.")
        else:
            st.success(f"Prediction: {predicted_label.title()} ({confidence:.2%} confidence)")
        st.subheader("Class Probabilities")
        st.json({key: round(value, 5) for key, value in probabilities.items()})
        selected_stem = model_lookup[selected_label].stem
        if not metrics_df.empty:
            metric_row = metrics_df.loc[metrics_df["model_name"] == selected_stem]
            if not metric_row.empty:
                metric_row = metric_row.iloc[0]
                st.caption(
                    f"Selected model test accuracy: {metric_row['accuracy']:.4f} | "
                    f"weighted F1: {metric_row['f1_weighted']:.4f}"
                )
        if selected_stem == "custom_cnn":
            st.warning(
                "This CNN is included mainly for model comparison. "
                "For final submission or demos, use MobileNetV3-Small (Final Model)."
            )

    with detect_tab:
        model = load_yolo_model()
        if model is None:
            st.info("YOLOv8 detection weights are not available yet. Run the detection training script first.")
        else:
            results = model.predict(np.array(image), conf=0.25, verbose=False)
            plotted = results[0].plot()
            st.image(plotted, caption="YOLOv8 Detection Output", width="stretch")
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                detected_rows = []
                for cls_id, conf in zip(boxes.cls.tolist(), boxes.conf.tolist()):
                    detected_rows.append(
                        {
                            "label": results[0].names[int(cls_id)],
                            "confidence": round(float(conf), 4),
                        }
                    )
                st.dataframe(pd.DataFrame(detected_rows), width="stretch")
            else:
                st.warning("No detection boxes were returned for this image at the current confidence threshold.")
