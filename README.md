# Aerial Object Classification & Detection

Deep learning project for classifying aerial images as `bird` or `drone`, with an optional YOLOv8 object-detection extension.

## Final Outcome

- Final selected model: `mobilenet_v3_small`
- Test Accuracy: `0.9628`
- Test Weighted F1: `0.9629`
- Comparison file: `artifacts/metrics/model_comparison.csv`

## Project Files

- `Aerial_Object_Classification_Final_Submission.ipynb`
  Final notebook with the full project flow, results, and discussion.
- `app.py`
  Streamlit application for Bird vs Drone image classification.
- `run_pipeline.py`
  Reproducible training pipeline for the two classification models.
- `src/aerial_object_classification/train.py`
  Core classification training and evaluation pipeline.
- `src/aerial_object_classification/train_detection.py`
  Optional YOLOv8 detection training entry point.
- `artifacts/checkpoints/*.pt`
  Saved model checkpoints for the trained classifiers.
- `artifacts/figures/*.png`
  Exported class distribution, training history, and confusion matrix plots.
- `artifacts/Aerial_Object_Classification_Model_Report.md`
  Final project explanation document.
- `artifacts/Aerial_Object_Classification_Model_Report.pdf`
  Final PDF report for submission/review.
- `artifacts/yolo_runs/bird_drone_detector/`
  Optional YOLOv8 training outputs including `best.pt`, result curves, confusion matrix, and sample predictions.

## Project Structure

```text
Aerial Object Classification & Detection/
├── Aerial_Object_Classification_Final_Submission.ipynb
├── app.py
├── run_pipeline.py
├── requirements.txt
├── classification_dataset/
├── object_detection_Dataset/
├── artifacts/
│   ├── checkpoints/
│   ├── figures/
│   ├── metrics/
│   └── Aerial_Object_Classification_Model_Report.md
└── src/
    └── aerial_object_classification/
```

## Dataset Summary

Classification dataset:
- Train: `2662` images
- Validation: `442` images
- Test: `215` images
- Classes: `bird`, `drone`

Object detection dataset:
- YOLO-format images with paired label files
- Train: `2728`
- Validation: `448`
- Test: `224`

## Optional Detection Metrics

Lightweight YOLOv8 (`yolov8n`, 1 CPU epoch):

- Precision: `0.7395`
- Recall: `0.5237`
- mAP50: `0.5963`
- mAP50-95: `0.3279`

## Models Compared

- `custom_cnn`
  Lightweight baseline built from scratch.
- `mobilenet_v3_small`
  Transfer-learning model used as the final selected classifier.

## Current Metrics

| Model | Accuracy | Precision | Recall | Weighted F1 | Best Epoch | Training Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mobilenet_v3_small | 0.9628 | 0.9636 | 0.9628 | 0.9629 | 2 | 249.30 |
| custom_cnn | 0.7907 | 0.8017 | 0.7907 | 0.7844 | 3 | 371.61 |

## How to Run

Install dependencies:

```bash
python3 -m pip install --user -r requirements.txt
```

Train both classification models and regenerate comparison outputs:

```bash
python3 run_pipeline.py
```

Project explanation report:

```bash
See `artifacts/Aerial_Object_Classification_Model_Report.md` and `artifacts/Aerial_Object_Classification_Model_Report.pdf`
```

Run the Streamlit app:

```bash
python3 -m streamlit run app.py
```

Run optional YOLOv8 detection training:

```bash
python3 -m src.aerial_object_classification.train_detection --epochs 1 --imgsz 320 --batch 16
```

## Business Value

This project can act as a first-stage screening tool in restricted-airspace monitoring, wildlife protection near airports, and defense surveillance operations. The selected MobileNet model is accurate enough to reduce false alarms while remaining light enough for interactive use.

## Important Note

Some bird and drone images are easy to confuse, especially dark silhouettes against the sky. To avoid overconfident wrong predictions in the app, classification results below `75%` confidence are shown as **uncertain** and treated as cases that need checking.
