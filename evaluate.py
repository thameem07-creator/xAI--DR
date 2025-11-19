import argparse
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset import IDRiDDataset, build_dataloaders, build_transforms
from model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the trained ResNet50 on IDRiD.")
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--labels_csv", required=True)
    parser.add_argument("--num_classes", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pth")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def collect_predictions(model: torch.nn.Module, dataloader: DataLoader, device: torch.device):
    model.eval()
    all_logits, all_labels = [], []
    for inputs, targets in tqdm(dataloader, desc="Test"):
        inputs = inputs.to(device)
        outputs = model(inputs)
        probs = F.softmax(outputs, dim=1).cpu()
        all_logits.append(probs)
        all_labels.append(targets)
    return torch.cat(all_logits), torch.cat(all_labels)


def save_confusion_matrix(cm, classes: List[str], save_path: str) -> None:
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = range(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha="right")
    plt.yticks(tick_marks, classes)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def main() -> None:
    args = parse_args()
    os.makedirs("results", exist_ok=True)

    dataset = IDRiDDataset(args.image_dir, args.labels_csv, transform=build_transforms())
    loaders = build_dataloaders(dataset, batch_size=args.batch_size, num_workers=args.num_workers)
    test_loader = loaders["test"]

    device = torch.device(args.device)
    model = build_model(args.num_classes)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)

    probs, labels = collect_predictions(model, test_loader, device)
    preds = probs.argmax(dim=1)

    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="macro")
    cm = confusion_matrix(labels, preds)

    class_names = [str(i) for i in range(args.num_classes)]
    save_confusion_matrix(cm, class_names, "results/confusion_matrix.png")

    with open("results/metrics.txt", "w") as f:
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"F1-score: {f1:.4f}\n")
        f.write(f"Confusion Matrix:\n{cm}\n")

    print("Evaluation complete. Metrics saved to results/metrics.txt")


if __name__ == "__main__":
    main()

