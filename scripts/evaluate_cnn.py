
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from cnn_model import SeverityCNN


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the road defect severity CNN."
    )
    parser.add_argument(
        "--data",
        default="data/cnn_severity",
        help="Root folder containing train, val and test."
    )
    parser.add_argument(
        "--weights",
        default="models/severity_cnn.pt",
        help="Path to the trained CNN checkpoint."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16
    )
    args = parser.parse_args()

    # Validate paths
    test_dir = Path(args.data) / "test"
    weights_path = Path(args.weights)

    if not test_dir.exists():
        raise SystemExit(f"Test folder not found: {test_dir}")

    if not weights_path.exists():
        raise SystemExit(f"Model checkpoint not found: {weights_path}")

    if not any(test_dir.iterdir()):
        raise SystemExit(f"Test folder is empty: {test_dir}")

    # Use the same preprocessing as CNN training
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    test_dataset = datasets.ImageFolder(
        test_dir,
        transform=transform
    )

    if len(test_dataset.classes) != 2:
        raise SystemExit(
            f"Expected Low and High classes, found: "
            f"{test_dataset.classes}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("CNN SEVERITY MODEL EVALUATION")
    print("=" * 60)
    print("Device:", device)
    print("Test images:", len(test_dataset))
    print("Dataset class order:", test_dataset.classes)

    # Load the trained checkpoint
    checkpoint = torch.load(
        weights_path,
        map_location=device,
        weights_only=False
    )

    classes = checkpoint.get("classes", test_dataset.classes)

    if classes != test_dataset.classes:
        raise SystemExit(
            "Class order mismatch!\n"
            f"Checkpoint classes: {classes}\n"
            f"Test dataset classes: {test_dataset.classes}\n"
            "Check the class folders and retrain if necessary."
        )

    if "high" not in classes or "low" not in classes:
        raise SystemExit(
            f"Expected classes 'high' and 'low', found: {classes}"
        )

    high_index = classes.index("high")

    model = SeverityCNN(
        num_classes=len(classes)
    ).to(device)

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    y_true = []
    y_pred = []
    high_probabilities = []

    # Collect predictions and High-severity probabilities
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)

            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)

            predictions = logits.argmax(dim=1)

            y_true.extend(labels.tolist())
            y_pred.extend(predictions.cpu().tolist())
            high_probabilities.extend(
                probabilities[:, high_index].cpu().tolist()
            )

    print("\n--- Standard classification results ---")
    print(f"Test accuracy: {accuracy_score(y_true, y_pred):.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(classes))),
            target_names=classes,
            zero_division=0,
            digits=4
        )
    )

    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(classes)))
    ))

    # Diagnostic threshold analysis.
    # A High prediction is made when P(High) >= threshold.
    # These results are diagnostic; use validation data to select
    # a threshold and reserve test data for final evaluation.
    print("\n--- High-severity threshold analysis ---")
    print(
        f"{'Threshold':<12}"
        f"{'Accuracy':<12}"
        f"{'High Precision':<17}"
        f"{'High Recall':<14}"
        f"{'High F1':<10}"
    )

    for threshold in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70):
        threshold_predictions = [
            high_index if probability >= threshold
            else classes.index("low")
            for probability in high_probabilities
        ]

        high_precision = precision_score(
            y_true,
            threshold_predictions,
            pos_label=high_index,
            zero_division=0
        )
        high_recall = recall_score(
            y_true,
            threshold_predictions,
            pos_label=high_index,
            zero_division=0
        )
        high_f1 = f1_score(
            y_true,
            threshold_predictions,
            pos_label=high_index,
            zero_division=0
        )
        accuracy = accuracy_score(
            y_true,
            threshold_predictions
        )

        print(
            f"{threshold:<12.2f}"
            f"{accuracy:<12.4f}"
            f"{high_precision:<17.4f}"
            f"{high_recall:<14.4f}"
            f"{high_f1:<10.4f}"
        )

    print("\nEvaluation complete.")
    print("No model weights were changed.")


if __name__ == "__main__":
    main()
