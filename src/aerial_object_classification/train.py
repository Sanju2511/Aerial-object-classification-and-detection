import argparse
import copy
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from torch.optim import AdamW

from .config import TrainingConfig
from .data import build_dataloaders, count_images_by_class
from .models import create_model
from .plots import plot_class_distribution, plot_confusion_matrix, plot_training_history
from .utils import ensure_dir, get_device, save_json, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train aerial object classification models.")
    parser.add_argument("--model-name", choices=["custom_cnn", "mobilenet_v3_small"], required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--fine-tune-epochs", type=int, default=0)
    parser.add_argument("--fine-tune-lr", type=float, default=3e-4)
    return parser.parse_args()


def run_epoch(model, dataloader, criterion, device, optimizer=None):
    is_training = optimizer is not None
    model.train(is_training)
    running_loss = 0.0
    all_targets = []
    all_predictions = []

    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            predictions = outputs.argmax(dim=1)
            if is_training:
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        all_targets.extend(targets.cpu().numpy())
        all_predictions.extend(predictions.cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_accuracy = accuracy_score(all_targets, all_predictions)
    return epoch_loss, epoch_accuracy


def evaluate_model(model, dataloader, labels, device):
    model.eval()
    y_true = []
    y_pred = []
    probabilities = []

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1)

            y_true.extend(targets.numpy())
            y_pred.extend(predictions.cpu().numpy())
            probabilities.extend(probs.cpu().numpy())

    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    results = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, target_names=labels, output_dict=True, zero_division=0),
    }
    return results, y_true, y_pred, np.array(probabilities)


def save_prediction_samples(dataset, probabilities, labels, output_path: Path, limit: int = 25):
    rows = []
    for index, (path, target_idx) in enumerate(dataset.samples[:limit]):
        probs = probabilities[index]
        pred_idx = int(np.argmax(probs))
        rows.append(
            {
                "image_path": path,
                "actual_label": labels[target_idx],
                "predicted_label": labels[pred_idx],
                "confidence": round(float(probs[pred_idx]), 5),
            }
        )
    ensure_dir(output_path.parent)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def unfreeze_last_mobilenet_blocks(model):
    for parameter in model.features[-4:].parameters():
        parameter.requires_grad = True


def train_model(config: TrainingConfig):
    set_seed(config.random_seed)
    for path in [config.checkpoints_dir, config.figures_dir, config.metrics_dir]:
        ensure_dir(path)

    counts_by_split = {
        "train": count_images_by_class(config.train_dir),
        "valid": count_images_by_class(config.valid_dir),
        "test": count_images_by_class(config.test_dir),
    }
    plot_class_distribution(counts_by_split, config.figures_dir / "class_distribution.png")

    train_dataset, valid_dataset, test_dataset, train_loader, valid_loader, test_loader = build_dataloaders(config)
    labels = train_dataset.classes
    device = get_device()

    model = create_model(config.model_name, num_classes=len(labels), freeze_backbone=config.freeze_backbone)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history = []
    best_state = None
    best_val_accuracy = -1.0
    best_epoch = 0
    patience_counter = 0
    start_time = time.time()

    for epoch in range(1, config.epochs + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_accuracy = run_epoch(model, valid_loader, criterion, device)
        print(
            f"[{config.model_name}] epoch={epoch} train_loss={train_loss:.4f} "
            f"train_acc={train_accuracy:.4f} val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}",
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch
            patience_counter = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                break

    if best_state is None:
        raise RuntimeError("Training finished without capturing a best model state.")

    model.load_state_dict(best_state)

    if config.model_name == "mobilenet_v3_small" and config.freeze_backbone and config.fine_tune_epochs > 0:
        unfreeze_last_mobilenet_blocks(model)
        optimizer = AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=config.fine_tune_lr,
            weight_decay=config.weight_decay,
        )
        for fine_epoch in range(1, config.fine_tune_epochs + 1):
            epoch_number = len(history) + 1
            train_loss, train_accuracy = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
            val_loss, val_accuracy = run_epoch(model, valid_loader, criterion, device)
            print(
                f"[{config.model_name}] fine_tune_epoch={fine_epoch} train_loss={train_loss:.4f} "
                f"train_acc={train_accuracy:.4f} val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}",
                flush=True,
            )
            history.append(
                {
                    "epoch": epoch_number,
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "val_loss": val_loss,
                    "val_accuracy": val_accuracy,
                }
            )
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                best_epoch = epoch_number
                best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)

    training_time_seconds = time.time() - start_time
    test_results, _, _, probabilities = evaluate_model(model, test_loader, labels, device)

    checkpoint_path = config.checkpoints_dir / f"{config.model_name}.pt"
    torch.save(
        {
            "model_name": config.model_name,
            "class_names": labels,
            "image_size": config.image_size,
            "state_dict": model.state_dict(),
        },
        checkpoint_path,
    )

    plot_training_history(history, config.figures_dir / f"{config.model_name}_history.png")
    plot_confusion_matrix(
        np.array(test_results["confusion_matrix"]),
        labels,
        config.figures_dir / f"{config.model_name}_confusion_matrix.png",
    )
    save_prediction_samples(
        test_dataset,
        probabilities,
        labels,
        config.metrics_dir / f"{config.model_name}_sample_predictions.csv",
    )

    summary = {
        "model_name": config.model_name,
        "best_epoch": best_epoch,
        "training_time_seconds": round(training_time_seconds, 2),
        **test_results,
    }
    save_json(summary, config.metrics_dir / f"{config.model_name}_metrics.json")
    save_json({"history": history}, config.metrics_dir / f"{config.model_name}_history.json")
    return summary


def main():
    args = parse_args()
    config = TrainingConfig(
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        freeze_backbone=args.freeze_backbone,
        fine_tune_epochs=args.fine_tune_epochs,
        fine_tune_lr=args.fine_tune_lr,
    )
    results = train_model(config)
    print(results)


if __name__ == "__main__":
    main()
