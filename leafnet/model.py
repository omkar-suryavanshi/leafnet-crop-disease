"""EfficientNet-B0 with a new 3-class head, plus Grad-CAM for explanations."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


def build_model(num_classes: int = 3, pretrained: bool = True, freeze_backbone: bool = False) -> nn.Module:
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier[1].in_features, num_classes))
    if freeze_backbone:
        for p in model.features.parameters():
            p.requires_grad = False
    return model


class GradCAM:
    """Highlights the image regions that pushed the model towards a class.
    Uses gradients flowing into the last convolutional block."""

    def __init__(self, model: nn.Module, layer: nn.Module | None = None):
        self.model = model.eval()
        layer = layer or model.features[-1]
        self.acts = self.grads = None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        x = x.requires_grad_(True)
        logits = self.model(x)
        probs = logits.softmax(1)[0]
        class_idx = int(probs.argmax()) if class_idx is None else class_idx
        self.model.zero_grad()
        logits[0, class_idx].backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)            # importance of each channel
        cam = F.relu((weights * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.detach().cpu().numpy(), probs.detach().cpu().numpy()
