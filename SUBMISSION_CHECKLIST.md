# Submission Checklist

This file maps the project folder to the required deliverables shown in the project brief.

## 1. Trained Models

- Classification baseline checkpoint: `artifacts/checkpoints/custom_cnn.pt`
- Final transfer-learning checkpoint: `artifacts/checkpoints/mobilenet_v3_small.pt`
- Optional YOLOv8 detector weights: `artifacts/yolo_runs/bird_drone_detector/weights/best.pt`

Status: Complete

## 2. Streamlit App for Classification / Detection

- App entry point: `app.py`
- Supports image classification from saved PyTorch checkpoints
- Supports optional YOLOv8 detection using trained weights
- Includes an uncertainty safeguard for low-confidence classification outputs

Status: Complete

## 3. Scripts and Notebook for Preprocessing, Training, Evaluation

- Main training pipeline: `run_pipeline.py`
- Classification training module: `src/aerial_object_classification/train.py`
- Detection training module: `src/aerial_object_classification/train_detection.py`
- Report generator: `generate_submission_report.py`
- Notebook generator: `generate_submission_notebook.py`
- Final notebook: `Aerial_Object_Classification_Final_Submission.ipynb`

Status: Complete

## 4. Model Comparison Report

- CSV comparison summary: `artifacts/metrics/model_comparison.csv`
- Markdown report: `artifacts/Aerial_Object_Classification_Model_Report.md`
- PDF report: `artifacts/Aerial_Object_Classification_Model_Report.pdf`

Status: Complete

## 5. GitHub Repository with Documentation

- Repository initialized locally with Git
- Main documentation: `README.md`
- Repo hygiene: `.gitignore`
- Submission checklist: `SUBMISSION_CHECKLIST.md`

Status: Complete for local GitHub-ready packaging

## 6. Well-Structured, Commented Code

- Modular source package under `src/aerial_object_classification/`
- Separate config, data, model, training, plotting, inference, and utility modules
- Supporting scripts kept at repo root for submission convenience

Status: Complete

## Final Metrics Snapshot

- Final classifier: `mobilenet_v3_small`
- Test accuracy: `0.9628`
- Test weighted F1: `0.9629`
- YOLOv8 optional detector mAP50: `0.5963`
- YOLOv8 optional detector mAP50-95: `0.3279`

## Final Notes

- The Streamlit app imports successfully and is ready to run locally with `python3 -m streamlit run app.py`.
- Port binding could not be tested inside the sandboxed environment, but the app code and model-loading path were validated.
- The notebook structure has been aligned to the earlier capstone-style submissions.
