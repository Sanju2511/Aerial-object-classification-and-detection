from pathlib import Path

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = PROJECT_ROOT / "Aerial_Object_Classification_Final_Submission.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(text: str):
    return nbf.v4.new_code_cell(text)


def main():
    cells = []

    cells.append(md("# **Project Name**"))
    cells.append(md("Aerial Object Classification & Detection"))

    cells.append(md("##### **Project Type**"))
    cells.append(md("Deep Learning | Computer Vision | Image Classification | Object Detection"))

    cells.append(md("# **Project Summary -**"))
    cells.append(
        md(
            "This capstone project builds an end-to-end deep learning solution to distinguish **birds** from **drones** in aerial imagery. "
            "The notebook covers dataset understanding, preprocessing, exploratory analysis, classification model comparison, optional YOLOv8 detection, "
            "artifact review, business interpretation, and deployment readiness through a Streamlit application."
        )
    )

    cells.append(md("# **GitHub Link -**"))
    cells.append(md("Repository can be uploaded from this completed project folder."))

    cells.append(md("# **Problem Statement**"))
    cells.append(
        md(
            "**Business Problem:** In aerial surveillance systems, birds and drones can appear visually similar from a distance. "
            "Misclassifying them may either trigger false alarms or miss genuine restricted-airspace intrusions. "
            "The goal is to build a reliable AI-based system that can classify these objects from images and optionally localize them with detection boxes."
        )
    )

    cells.append(md("# **General Guidelines** : -"))
    cells.append(
        md(
            "**1.** Well-structured, formatted, and commented code is included.\n\n"
            "**2.** The notebook is organized in a capstone-friendly storytelling format.\n\n"
            "**3.** Final artifacts are generated from the project pipeline and reused here for reporting.\n\n"
            "**4.** Model selection is based on measurable validation and test-set performance."
        )
    )

    cells.append(md("# ***Let's Begin !***"))

    cells.append(md("## ***1. Know Your Data***"))
    cells.append(md("### Import Libraries"))
    cells.append(
        code(
            "# Import Libraries\n"
            "from pathlib import Path\n"
            "import json\n"
            "import random\n"
            "import warnings\n"
            "\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from PIL import Image\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "from IPython.display import display, Markdown\n"
            "\n"
            "warnings.filterwarnings('ignore')\n"
            "plt.style.use('seaborn-v0_8-whitegrid')\n"
            "pd.set_option('display.max_columns', None)\n"
            "pd.set_option('display.float_format', lambda x: f'{x:0.4f}')"
        )
    )

    cells.append(md("### Project Paths"))
    cells.append(
        code(
            "# Project Paths\n"
            "PROJECT_ROOT = Path.cwd()\n"
            "CLASSIFICATION_ROOT = PROJECT_ROOT / 'classification_dataset'\n"
            "DETECTION_ROOT = PROJECT_ROOT / 'object_detection_Dataset'\n"
            "ARTIFACTS_ROOT = PROJECT_ROOT / 'artifacts'\n"
            "METRICS_DIR = ARTIFACTS_ROOT / 'metrics'\n"
            "FIGURES_DIR = ARTIFACTS_ROOT / 'figures'\n"
            "YOLO_RUN_DIR = ARTIFACTS_ROOT / 'yolo_runs' / 'bird_drone_detector'\n"
            "YOLO_DEMO_DIR = ARTIFACTS_ROOT / 'yolo_demo'\n"
            "\n"
            "for path in [CLASSIFICATION_ROOT, DETECTION_ROOT, ARTIFACTS_ROOT]:\n"
            "    print(path, '->', path.exists())"
        )
    )

    cells.append(md("### Dataset Loading"))
    cells.append(
        code(
            "# Dataset Loading\n"
            "def count_classification_images(base_dir):\n"
            "    rows = []\n"
            "    for split in ['train', 'valid', 'test']:\n"
            "        split_dir = base_dir / split\n"
            "        for class_dir in sorted(split_dir.iterdir()):\n"
            "            if class_dir.is_dir():\n"
            "                rows.append({\n"
            "                    'split': split,\n"
            "                    'class_name': class_dir.name,\n"
            "                    'image_count': len(list(class_dir.glob('*')))\n"
            "                })\n"
            "    return pd.DataFrame(rows)\n"
            "\n"
            "classification_df = count_classification_images(CLASSIFICATION_ROOT)\n"
            "classification_df"
        )
    )

    cells.append(md("### Dataset First View"))
    cells.append(
        code(
            "# Dataset First Look\n"
            "classification_df.head(10)"
        )
    )

    cells.append(md("### Dataset Rows & Columns count"))
    cells.append(
        code(
            "# Dataset Rows & Columns count\n"
            "print('Rows   :', classification_df.shape[0])\n"
            "print('Columns:', classification_df.shape[1])"
        )
    )

    cells.append(md("### Dataset Information"))
    cells.append(
        code(
            "# Dataset Information\n"
            "classification_df.info()"
        )
    )

    cells.append(md("### Duplicate Values"))
    cells.append(
        code(
            "# Duplicate Values\n"
            "classification_df.duplicated().sum()"
        )
    )

    cells.append(md("### Missing Values / Null Values"))
    cells.append(
        code(
            "# Missing Values / Null Values\n"
            "classification_df.isna().sum()"
        )
    )

    cells.append(md("### Statistical Summary"))
    cells.append(
        code(
            "# Statistical Summary\n"
            "classification_df.describe(include='all')"
        )
    )

    cells.append(md("### What did we know about our dataset?"))
    cells.append(
        md(
            "- The classification dataset contains two classes: **bird** and **drone**.\n"
            "- The dataset is already separated into **train**, **validation**, and **test** folders.\n"
            "- This structure is ideal for deep learning workflows because it reduces leakage risk and supports clear model comparison.\n"
            "- The problem is binary classification, which makes accuracy and weighted F1-score meaningful summary metrics."
        )
    )

    cells.append(md("## ***2. Understanding the Classification Dataset***"))
    cells.append(md("### Class Distribution Across Splits"))
    cells.append(
        code(
            "# Class Distribution Across Splits\n"
            "pivot_df = classification_df.pivot(index='split', columns='class_name', values='image_count').fillna(0).astype(int)\n"
            "pivot_df['total'] = pivot_df.sum(axis=1)\n"
            "pivot_df"
        )
    )

    cells.append(md("### Visualizing Class Distribution"))
    cells.append(
        code(
            "# Visualizing Class Distribution\n"
            "plt.figure(figsize=(9, 5))\n"
            "sns.barplot(data=classification_df, x='split', y='image_count', hue='class_name', palette='Set2')\n"
            "plt.title('Classification Dataset Class Distribution')\n"
            "plt.xlabel('Dataset Split')\n"
            "plt.ylabel('Number of Images')\n"
            "plt.show()"
        )
    )

    cells.append(md("### Exported Class Distribution Figure"))
    cells.append(
        code(
            "# Exported Class Distribution Figure\n"
            "display(Image.open(FIGURES_DIR / 'class_distribution.png'))"
        )
    )

    cells.append(md("### Split-wise Percentage Distribution"))
    cells.append(
        code(
            "# Split-wise Percentage Distribution\n"
            "percentage_df = classification_df.copy()\n"
            "percentage_df['split_total'] = percentage_df.groupby('split')['image_count'].transform('sum')\n"
            "percentage_df['percentage'] = 100 * percentage_df['image_count'] / percentage_df['split_total']\n"
            "percentage_df"
        )
    )

    cells.append(md("### Sample Images From Each Class"))
    cells.append(
        code(
            "# Sample Images From Each Class\n"
            "fig, axes = plt.subplots(2, 4, figsize=(14, 7))\n"
            "classes = ['bird', 'drone']\n"
            "for row, class_name in enumerate(classes):\n"
            "    image_paths = sorted((CLASSIFICATION_ROOT / 'train' / class_name).glob('*'))[:4]\n"
            "    for col, image_path in enumerate(image_paths):\n"
            "        img = Image.open(image_path)\n"
            "        axes[row, col].imshow(img)\n"
            "        axes[row, col].set_title(f'{class_name.title()}\\n{image_path.name[:20]}')\n"
            "        axes[row, col].axis('off')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        )
    )

    cells.append(md("### Image Resolution Analysis"))
    cells.append(
        code(
            "# Image Resolution Analysis\n"
            "sample_records = []\n"
            "for split in ['train', 'valid', 'test']:\n"
            "    for class_name in ['bird', 'drone']:\n"
            "        image_paths = list((CLASSIFICATION_ROOT / split / class_name).glob('*'))[:100]\n"
            "        for image_path in image_paths:\n"
            "            with Image.open(image_path) as img:\n"
            "                width, height = img.size\n"
            "            sample_records.append({\n"
            "                'split': split,\n"
            "                'class_name': class_name,\n"
            "                'width': width,\n"
            "                'height': height,\n"
            "                'aspect_ratio': width / height\n"
            "            })\n"
            "image_stats_df = pd.DataFrame(sample_records)\n"
            "image_stats_df.head()"
        )
    )

    cells.append(md("### Resolution Summary"))
    cells.append(
        code(
            "# Resolution Summary\n"
            "image_stats_df[['width', 'height', 'aspect_ratio']].describe()"
        )
    )

    cells.append(md("### Aspect Ratio Distribution"))
    cells.append(
        code(
            "# Aspect Ratio Distribution\n"
            "plt.figure(figsize=(8, 4))\n"
            "sns.histplot(image_stats_df['aspect_ratio'], bins=30, kde=True, color='teal')\n"
            "plt.title('Distribution of Image Aspect Ratios')\n"
            "plt.show()"
        )
    )

    cells.append(md("### Inference from Data Understanding"))
    cells.append(
        md(
            "The dataset is **reasonably balanced** and visually diverse. "
            "Image sizes vary, so resizing is necessary before training. "
            "Because the visual appearance can change with scale, background, and angle, augmentation becomes important to improve generalization."
        )
    )

    cells.append(md("## ***3. Understanding the Detection Dataset***"))
    cells.append(md("### Detection Configuration File"))
    cells.append(
        code(
            "# Detection Configuration File\n"
            "data_yaml_path = DETECTION_ROOT / 'data.yaml'\n"
            "print(data_yaml_path.read_text())"
        )
    )

    cells.append(md("### Detection Dataset Size"))
    cells.append(
        code(
            "# Detection Dataset Size\n"
            "detection_rows = []\n"
            "for split in ['train', 'valid', 'test']:\n"
            "    detection_rows.append({\n"
            "        'split': split,\n"
            "        'images': len(list((DETECTION_ROOT / split / 'images').glob('*'))),\n"
            "        'labels': len(list((DETECTION_ROOT / split / 'labels').glob('*')))\n"
            "    })\n"
            "detection_df = pd.DataFrame(detection_rows)\n"
            "detection_df"
        )
    )

    cells.append(md("### Sample YOLO Annotation Files"))
    cells.append(
        code(
            "# Sample YOLO Annotation Files\n"
            "sample_label_paths = sorted((DETECTION_ROOT / 'train' / 'labels').glob('*.txt'))[:3]\n"
            "for path in sample_label_paths:\n"
            "    print('---', path.name, '---')\n"
            "    print(path.read_text()[:300])"
        )
    )

    cells.append(md("### Detection Dataset Observation"))
    cells.append(
        md(
            "The object-detection dataset is already stored in **YOLO format**, so no manual annotation conversion was needed. "
            "That made it possible to add an optional detector as an extension to the core classification project."
        )
    )

    cells.append(md("## ***4. Data Cleaning and Preprocessing***"))
    cells.append(md("### Preprocessing Strategy"))
    cells.append(
        md(
            "- Images were resized to fixed square shapes for batch training.\n"
            "- Pixel values were normalized using ImageNet mean and standard deviation.\n"
            "- Corrupted/truncated image loading was handled safely in the training pipeline.\n"
            "- Separate transforms were used for training and evaluation."
        )
    )

    cells.append(md("### Data Augmentation Strategy"))
    cells.append(
        md(
            "- Random horizontal flip\n"
            "- Small random rotation\n"
            "- Controlled color jitter\n\n"
            "These transformations help the model tolerate lighting changes, viewpoint shifts, and mild orientation variation."
        )
    )

    cells.append(md("### Why No Null Imputation?"))
    cells.append(
        md(
            "This project works on image folders rather than tabular columns, so null-value imputation is not a major preprocessing concern here. "
            "The equivalent concern is whether image files are missing or unreadable, and the pipeline was written to be robust to truncated images."
        )
    )

    cells.append(md("## ***5. Exploratory Data Analysis***"))
    cells.append(md("### Univariate Analysis"))
    cells.append(
        code(
            "# Univariate Analysis\n"
            "classification_df.groupby('class_name')['image_count'].sum().sort_values(ascending=False).to_frame('total_images')"
        )
    )

    cells.append(md("### Bivariate Analysis"))
    cells.append(
        code(
            "# Bivariate Analysis\n"
            "pivot_df[['bird', 'drone']].plot(kind='bar', figsize=(8, 5), colormap='Accent')\n"
            "plt.title('Bird vs Drone Counts by Dataset Split')\n"
            "plt.ylabel('Image Count')\n"
            "plt.xticks(rotation=0)\n"
            "plt.show()"
        )
    )

    cells.append(md("### Multivariate-style Image Property Analysis"))
    cells.append(
        code(
            "# Multivariate-style Image Property Analysis\n"
            "sns.pairplot(image_stats_df[['width', 'height', 'aspect_ratio', 'class_name']], hue='class_name', corner=True)\n"
            "plt.show()"
        )
    )

    cells.append(md("### EDA Findings"))
    cells.append(
        md(
            "- The train/validation/test split is consistent and usable as-is.\n"
            "- The class imbalance is mild, so no resampling was necessary.\n"
            "- Image dimensions vary enough to justify a standardized resize step.\n"
            "- Transfer learning is likely to work well because the dataset is moderate in size and contains natural-image features."
        )
    )

    cells.append(md("## ***6. Feature Engineering and Statistical Considerations***"))
    cells.append(md("### Feature Engineering"))
    cells.append(
        md(
            "In computer vision projects like this one, feature engineering is usually handled by the neural network rather than manual column creation. "
            "The learned convolutional filters become the feature extractors. "
            "Here, augmentation effectively acts as representation engineering by exposing the model to more realistic visual variation."
        )
    )

    cells.append(md("### Statistical Significance / Validation Logic"))
    cells.append(
        md(
            "Instead of classical statistical hypothesis testing, the project uses a **validation split + untouched test split** strategy. "
            "This is the most appropriate evaluation setup for a deep learning image-classification task because it provides honest generalization estimates."
        )
    )

    cells.append(md("### Class Imbalance Technique"))
    cells.append(
        md(
            "No SMOTE or oversampling technique was applied because the class distribution was already fairly balanced. "
            "Weighted metrics were still used to ensure the final comparison remained robust."
        )
    )

    cells.append(md("## ***7. Model Building***"))
    cells.append(md("### Models Used in This Project"))
    cells.append(
        md(
            "**1. Custom CNN**\n\n"
            "A baseline architecture built from convolution, pooling, batch normalization, dropout, and dense layers.\n\n"
            "**2. MobileNetV3-Small (Transfer Learning)**\n\n"
            "A lightweight pretrained backbone chosen for efficient inference and strong representation learning."
        )
    )

    cells.append(md("### Why These Models Were Chosen"))
    cells.append(
        md(
            "- The custom CNN provides a simple benchmark trained from scratch.\n"
            "- MobileNetV3-Small is efficient and well suited for deployment scenarios like Streamlit demos and edge-style inference.\n"
            "- Comparing both models helps show the practical benefit of transfer learning on this dataset."
        )
    )

    cells.append(md("### Training Configuration Review"))
    cells.append(
        code(
            "# Training Configuration Review\n"
            "config_summary = pd.DataFrame([\n"
            "    {'model_name': 'custom_cnn', 'image_size': 128, 'batch_size': 64, 'epochs': 3, 'learning_rate': 0.001, 'strategy': 'train from scratch'},\n"
            "    {'model_name': 'mobilenet_v3_small', 'image_size': 160, 'batch_size': 64, 'epochs': 3, 'learning_rate': 0.0007, 'strategy': 'transfer learning + fine-tuning'}\n"
            "])\n"
            "config_summary"
        )
    )

    cells.append(md("## ***8. Model Evaluation***"))
    cells.append(md("### Load Classification Metrics"))
    cells.append(
        code(
            "# Load Classification Metrics\n"
            "metrics_rows = []\n"
            "for path in sorted(METRICS_DIR.glob('*_metrics.json')):\n"
            "    if path.name == 'yolo_detection_metrics.json':\n"
            "        continue\n"
            "    with path.open() as file_obj:\n"
            "        metrics_rows.append(json.load(file_obj))\n"
            "metrics_df = pd.DataFrame(metrics_rows)\n"
            "metrics_df[['model_name', 'accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted', 'best_epoch', 'training_time_seconds']]"
        )
    )

    cells.append(md("### Model Comparison Table"))
    cells.append(
        code(
            "# Model Comparison Table\n"
            "comparison_df = pd.read_csv(METRICS_DIR / 'model_comparison.csv')\n"
            "comparison_df"
        )
    )

    cells.append(md("### Why Weighted F1-score Was Chosen"))
    cells.append(
        md(
            "Weighted F1-score balances **precision** and **recall** and remains reliable even when class counts are not perfectly equal. "
            "This makes it a stronger final-selection metric than raw accuracy alone."
        )
    )

    cells.append(md("### Classification Report - Final Model"))
    cells.append(
        code(
            "# Classification Report - Final Model\n"
            "final_metrics_path = METRICS_DIR / 'mobilenet_v3_small_metrics.json'\n"
            "with final_metrics_path.open() as file_obj:\n"
            "    final_metrics = json.load(file_obj)\n"
            "classification_report_df = pd.DataFrame(final_metrics['classification_report']).T\n"
            "classification_report_df"
        )
    )

    cells.append(md("### Confusion Matrix - Custom CNN"))
    cells.append(
        code(
            "# Confusion Matrix - Custom CNN\n"
            "display(Image.open(FIGURES_DIR / 'custom_cnn_confusion_matrix.png'))"
        )
    )

    cells.append(md("### Confusion Matrix - MobileNetV3-Small"))
    cells.append(
        code(
            "# Confusion Matrix - MobileNetV3-Small\n"
            "display(Image.open(FIGURES_DIR / 'mobilenet_v3_small_confusion_matrix.png'))"
        )
    )

    cells.append(md("### Training Curves - Custom CNN"))
    cells.append(
        code(
            "# Training Curves - Custom CNN\n"
            "display(Image.open(FIGURES_DIR / 'custom_cnn_history.png'))"
        )
    )

    cells.append(md("### Training Curves - MobileNetV3-Small"))
    cells.append(
        code(
            "# Training Curves - MobileNetV3-Small\n"
            "display(Image.open(FIGURES_DIR / 'mobilenet_v3_small_history.png'))"
        )
    )

    cells.append(md("### Sample Predictions - Final Model"))
    cells.append(
        code(
            "# Sample Predictions - Final Model\n"
            "sample_predictions_df = pd.read_csv(METRICS_DIR / 'mobilenet_v3_small_sample_predictions.csv')\n"
            "sample_predictions_df.head(10)"
        )
    )

    cells.append(md("### Final Model Selection"))
    cells.append(
        md(
            "The final selected model is **MobileNetV3-Small** because it achieved the best weighted F1-score and accuracy on the test set. "
            "It also offers a practical deployment advantage due to its lightweight architecture."
        )
    )

    cells.append(md("## ***9. Optional YOLOv8 Object Detection***"))
    cells.append(md("### Why Add Object Detection?"))
    cells.append(
        md(
            "Classification tells us **what** the object is, but detection tells us **what and where** the object is. "
            "In surveillance use cases, bounding boxes improve operator trust and make the system more action-oriented."
        )
    )

    cells.append(md("### YOLOv8 Detection Metrics"))
    cells.append(
        code(
            "# YOLOv8 Detection Metrics\n"
            "yolo_metrics_path = METRICS_DIR / 'yolo_detection_metrics.json'\n"
            "with yolo_metrics_path.open() as file_obj:\n"
            "    yolo_metrics = json.load(file_obj)\n"
            "pd.DataFrame([yolo_metrics])"
        )
    )

    cells.append(md("### YOLOv8 Training Results"))
    cells.append(
        code(
            "# YOLOv8 Training Results\n"
            "yolo_results_df = pd.read_csv(YOLO_RUN_DIR / 'results.csv')\n"
            "yolo_results_df"
        )
    )

    cells.append(md("### YOLOv8 Result Curves"))
    cells.append(
        code(
            "# YOLOv8 Result Curves\n"
            "display(Image.open(YOLO_RUN_DIR / 'results.png'))"
        )
    )

    cells.append(md("### YOLOv8 Confusion Matrix"))
    cells.append(
        code(
            "# YOLOv8 Confusion Matrix\n"
            "display(Image.open(YOLO_RUN_DIR / 'confusion_matrix.png'))"
        )
    )

    cells.append(md("### YOLOv8 Sample Validation Predictions"))
    cells.append(
        code(
            "# YOLOv8 Sample Validation Predictions\n"
            "display(Image.open(YOLO_RUN_DIR / 'val_batch0_pred.jpg'))"
        )
    )

    cells.append(md("### YOLOv8 Single Demo Prediction"))
    cells.append(
        code(
            "# YOLOv8 Single Demo Prediction\n"
            "display(Image.open(YOLO_DEMO_DIR / 'sample_detection_prediction.jpg'))"
        )
    )

    cells.append(md("### Detection Takeaway"))
    cells.append(
        md(
            "The YOLOv8 detector was trained for only **1 CPU epoch**, so its metrics are meant as a proof-of-work extension rather than a fully optimized detector. "
            "Even so, it demonstrates that the repository now supports both classification and localization workflows."
        )
    )

    cells.append(md("## ***10. Deployment***"))
    cells.append(md("### Streamlit App Overview"))
    cells.append(
        md(
            "The Streamlit application supports:\n"
            "- Image upload\n"
            "- Classification using saved PyTorch checkpoints\n"
            "- Optional detection using trained YOLO weights\n"
            "- Display of probability outputs and detection summaries\n"
            "- An uncertainty safeguard for low-confidence classification outputs"
        )
    )

    cells.append(md("### Why Add an Uncertainty Threshold?"))
    cells.append(
        md(
            "Some real-world images, especially dark silhouettes against a bright sky, can confuse even the final MobileNet model. "
            "To make the demo safer and more realistic, the app flags predictions below **75% confidence** as **uncertain** and recommends manual review instead of treating them as final decisions."
        )
    )

    cells.append(md("### Application Entry Point"))
    cells.append(
        code(
            "# Application Entry Point\n"
            "app_file = PROJECT_ROOT / 'app.py'\n"
            "print(app_file)\n"
            "print(app_file.read_text()[:1500])"
        )
    )

    cells.append(md("## ***11. Conclusion***"))
    cells.append(
        md(
            "This project successfully built an aerial object understanding pipeline with both **image classification** and **optional object detection**. "
            "The classification task was solved very effectively using transfer learning, with MobileNetV3-Small delivering strong test performance. "
            "The detection extension proves that the project can also move toward full surveillance-style visual localization."
        )
    )

    cells.append(md("## ***12. Business Suggestions / Solution***"))
    cells.append(
        md(
            "**1. Restricted Airspace Monitoring:** Use the final classifier as a first-stage alert filter to reduce false alarms caused by birds.\n\n"
            "**2. Airport Safety:** Deploy the model near runway-monitoring systems to differentiate bird activity from unauthorized drone motion.\n\n"
            "**3. Wildlife Monitoring:** Use the classification and detection workflows to study bird movement without confusing them with mechanical objects.\n\n"
            "**4. Production Improvement:** Train YOLO for more epochs and use additional augmentation to improve localization quality in real-world scenes."
        )
    )

    cells.append(md("## ***13. Final Result Summary***"))
    cells.append(
        code(
            "# Final Result Summary\n"
            "summary_df = pd.DataFrame([\n"
            "    {\n"
            "        'component': 'Final Classifier',\n"
            "        'model': 'mobilenet_v3_small',\n"
            "        'primary_metric': 'weighted_f1',\n"
            "        'value': final_metrics['f1_weighted']\n"
            "    },\n"
            "    {\n"
            "        'component': 'Final Classifier',\n"
            "        'model': 'mobilenet_v3_small',\n"
            "        'primary_metric': 'accuracy',\n"
            "        'value': final_metrics['accuracy']\n"
            "    },\n"
            "    {\n"
            "        'component': 'Optional Detector',\n"
            "        'model': 'yolov8n',\n"
            "        'primary_metric': 'mAP50',\n"
            "        'value': yolo_metrics['mAP50']\n"
            "    },\n"
            "    {\n"
            "        'component': 'Optional Detector',\n"
            "        'model': 'yolov8n',\n"
            "        'primary_metric': 'mAP50_95',\n"
            "        'value': yolo_metrics['mAP50_95']\n"
            "    }\n"
            "])\n"
            "summary_df"
        )
    )

    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.9",
        },
    }
    NOTEBOOK_PATH.write_text(nbf.writes(nb), encoding="utf-8")
    print(f"Saved notebook to {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
