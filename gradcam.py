import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class GradCAM:
    """Minimal Grad-CAM implementation for ResNet50."""

    def __init__(self, model: torch.nn.Module, target_layer: str = "layer4"):
        self.model = model
        self.model.eval()
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None
        modules = dict(model.named_modules())
        if target_layer not in modules:
            raise ValueError(f"Layer '{target_layer}' not found in model.")
        self.target_layer = modules[target_layer]
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_, __, output):
            self.activations = output.detach()

        def backward_hook(_, __, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def __call__(self, input_tensor: torch.Tensor, target_class: int) -> torch.Tensor:
        self.model.zero_grad()
        output = self.model(input_tensor)
        loss = output[:, target_class].sum()
        loss.backward()

        assert self.gradients is not None and self.activations is not None, "Hooks did not capture gradients."

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.squeeze().cpu()


def _denormalize(image: torch.Tensor) -> torch.Tensor:
    return image * IMAGENET_STD + IMAGENET_MEAN


def overlay_heatmap(image: torch.Tensor, heatmap: torch.Tensor) -> Image.Image:
    image = _denormalize(image).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    cmap = plt.get_cmap("jet")
    heatmap_color = cmap(heatmap.numpy())[:, :, :3]
    overlay = 0.5 * image + 0.5 * heatmap_color
    overlay = np.clip(overlay, 0, 1)
    return Image.fromarray((overlay * 255).astype(np.uint8))


def generate_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    save_path: str,
    target_layer: str = "layer4",
) -> torch.Tensor:
    """Generate and save a Grad-CAM overlay."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    gradcam = GradCAM(model, target_layer=target_layer)
    cam = gradcam(input_tensor, target_class)
    overlay = overlay_heatmap(input_tensor.squeeze().cpu(), cam)
    overlay.save(save_path)
    return cam

