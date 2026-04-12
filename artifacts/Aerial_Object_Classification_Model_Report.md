# Aerial Object Classification Model Report

## Domain Introduction
Aerial surveillance systems need to distinguish birds from drones to reduce false alarms in airports, defense zones, and wildlife monitoring systems.
A reliable classifier helps route potential intrusions for faster human review while avoiding unnecessary escalation caused by harmless bird movement.

## Project Introduction
This project focuses on a binary image classification task on aerial images with two classes: Bird and Drone.
The work includes data preparation, model training, evaluation, saved outputs, and a simple Streamlit prediction app.

## Objective
The main objective was to build a model that can separate birds and drones as accurately as possible from aerial images.
I also compared a custom CNN with a transfer learning model to decide which one was better for final use.

## Data Preprocessing
Images were resized to 224x224, normalized with ImageNet statistics, and organized using folder-based train, validation, and test splits.
Data augmentation included horizontal flips, small rotations, and color jitter to improve robustness to aerial viewpoint and lighting changes.

## EDA Findings
The dataset is nearly balanced across Bird and Drone classes, so no heavy imbalance correction was required.
Separate train, validation, and test folders reduce leakage risk and support honest model comparison.

## Feature Engineering
There was no manual feature engineering in the usual tabular sense because the models learn directly from image pixels.
Instead, data augmentation helped the model see more variation in angle, lighting, and object appearance.

## Statistical Significance / Validation Logic
A dedicated validation split and a final untouched test split were used to compare models consistently.
Weighted precision, recall, and F1-score were selected to measure performance robustly across both classes.

## Models Used
1. Custom CNN: chosen as a lightweight baseline that learns task-specific visual patterns from scratch.
2. MobileNetV3-Small: chosen as an efficient deployment-friendly transfer-learning model suitable for real-time applications.

## Evaluation Metric Choice
Weighted F1-score was treated as the primary comparison metric because it balances precision and recall while remaining stable under mild class imbalance.
Accuracy was retained as a supporting metric for easy business communication.

## Final Model Selection
The best final model is `mobilenet_v3_small` with weighted F1-score `0.9629` and accuracy `0.9628`.
It was selected because it produced the strongest balance between classification quality and deployment practicality on the held-out test set.

## Model Comparison

| Model | Accuracy | Precision | Recall | Weighted F1 | Best Epoch | Training Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mobilenet_v3_small | 0.9628 | 0.9636 | 0.9628 | 0.9629 | 2 | 249.30 |
| custom_cnn | 0.7907 | 0.8017 | 0.7907 | 0.7844 | 3 | 371.61 |

## Conclusion
This project shows that the bird vs drone classification task can be handled well with transfer learning on this dataset.
The final MobileNet model gives strong results and works well enough for a practical demo application.

## Deployment Safeguard
A simple confidence rule was added to the Streamlit app so low-confidence predictions are flagged for manual review.
This is useful for difficult silhouette images where the model can still get confused.

## Business Suggestion / Solution
Deploy the selected model as a first-stage screening tool in restricted airspace monitoring workflows to reduce manual review volume and speed up alert prioritization.
For production use, extend the system with the optional object-detection pipeline so operators can see localized evidence, not only image-level predictions.

## Optional YOLOv8 Detection
A lightweight `yolov8n` detector was also trained for 1 epoch on CPU as an optional extension to localize birds and drones in aerial scenes.
It achieved precision `0.7362`, recall `0.5237`, mAP50 `0.5962`, and mAP50-95 `0.3281`.
