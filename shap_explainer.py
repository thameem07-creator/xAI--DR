import os
from typing import Optional

import numpy as np
import shap
import torch
from PIL import Image


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def _normalize(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor - tensor.min()
    tensor = tensor / (tensor.max() + 1e-8)
    return tensor


def generate_shap(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    background_tensor: torch.Tensor,
    save_path: str,
    target_class: Optional[int] = None,
) -> torch.Tensor:
    """Generate SHAP pixel attributions and save as heatmap."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.eval()

    device = next(model.parameters()).device
    input_tensor = input_tensor.to(device)
    background_tensor = background_tensor.to(device)

    explainer = shap.GradientExplainer(model, background_tensor)
    shap_values = explainer.shap_values(input_tensor)

    if isinstance(shap_values, list):
        if target_class is None:
            shap_values = np.array(shap_values).mean(axis=0)
        else:
            shap_values = shap_values[target_class]
    shap_tensor = torch.from_numpy(shap_values).abs().mean(dim=1, keepdim=True)
    shap_tensor = _normalize(shap_tensor).squeeze()

    heatmap = (shap_tensor.numpy() * 255).astype(np.uint8)
    Image.fromarray(heatmap).save(save_path)
    return shap_tensor.cpu()

