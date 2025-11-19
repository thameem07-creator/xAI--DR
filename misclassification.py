import argparse
import os

import torch
from torchvision.utils import save_image
from tqdm.auto import tqdm

from dataset import IDRiDDataset, build_dataloaders, build_transforms
from fusion import fuse_maps, save_fusion
from gradcam import generate_gradcam
from model import build_model
from shap_explainer import generate_shap


def analyze_misclassifications(
    image_dir: str,
    labels_csv: str,
    num_classes: int,
    checkpoint: str,
    device: str = "cuda",
) -> None:
    os.makedirs("results/misclassified", exist_ok=True)

    dataset = IDRiDDataset(image_dir, labels_csv, transform=build_transforms())
    loaders = build_dataloaders(dataset)
    test_loader = loaders["test"]

    device = torch.device(device)
    model = build_model(num_classes)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.to(device).eval()

    background_tensor = next(iter(test_loader))[0][:8].to(device)

    for batch_idx, (inputs, labels) in enumerate(tqdm(test_loader, desc="Misclassification")):
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        preds = outputs.argmax(dim=1)
        mismatches = preds != labels

        for sample_idx in torch.where(mismatches)[0]:
            img = inputs[sample_idx]
            true_label = labels[sample_idx].item()
            pred_label = preds[sample_idx].item()
            base_dir = f"results/misclassified/sample_{batch_idx}_{sample_idx.item()}_true{true_label}_pred{pred_label}"
            os.makedirs(base_dir, exist_ok=True)

            original_path = os.path.join(base_dir, "original.png")
            save_image(img.cpu(), original_path, normalize=True)

            gradcam_path = os.path.join(base_dir, "gradcam.png")
            gradcam_map = generate_gradcam(model, img.unsqueeze(0), pred_label, gradcam_path)

            shap_path = os.path.join(base_dir, "shap.png")
            shap_map = generate_shap(model, img.unsqueeze(0), background_tensor, shap_path, target_class=pred_label)

            fusion_map = fuse_maps(gradcam_map, shap_map)
            save_fusion(fusion_map, os.path.join(base_dir, "fusion.png"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate explanations for misclassified samples.")
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--labels_csv", required=True)
    parser.add_argument("--num_classes", type=int, required=True)
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pth")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    analyze_misclassifications(
        args.image_dir,
        args.labels_csv,
        args.num_classes,
        args.checkpoint,
        args.device,
    )

