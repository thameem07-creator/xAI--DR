import os

import torch
from PIL import Image


def normalize_map(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor - tensor.min()
    tensor = tensor / (tensor.max() + 1e-8)
    return tensor


def fuse_maps(gradcam_map: torch.Tensor, shap_map: torch.Tensor) -> torch.Tensor:
    gradcam_map = normalize_map(gradcam_map)
    shap_map = normalize_map(shap_map)
    return 0.5 * gradcam_map + 0.5 * shap_map


def save_fusion(fusion_map: torch.Tensor, save_path: str) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    array = (fusion_map.numpy() * 255).astype("uint8")
    Image.fromarray(array).save(save_path)

