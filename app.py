"""Gradio demo:  python app.py   (then open http://127.0.0.1:7860)"""
from pathlib import Path

import gradio as gr
import matplotlib.cm as cm
import numpy as np
import torch
from PIL import Image

from leafnet.data import eval_tf, CLASSES
from leafnet.model import build_model, GradCAM

HERE = Path(__file__).parent
model = build_model(pretrained=False)
model.load_state_dict(torch.load(HERE / "results" / "model.pt", map_location="cpu"))
cam = GradCAM(model)

ADVICE = {
    "healthy": "No disease detected. Keep monitoring regularly.",
    "angular_leaf_spot": "Angular leaf spot (fungal). Remove infected leaves, avoid overhead watering, rotate crops.",
    "bean_rust": "Bean rust (fungal). Remove infected leaves; consider a fungicide and resistant varieties.",
}


def predict(img: Image.Image):
    if img is None:
        return None, None, ""
    img = img.convert("RGB")
    x = eval_tf(img).unsqueeze(0)
    heat, probs = cam(x)
    # overlay heatmap on the centre-cropped image the model actually saw
    base = np.asarray(img.resize((256, int(256 * img.height / img.width)) if img.width < img.height
                                 else (int(256 * img.width / img.height), 256)))
    h, w = base.shape[:2]
    top, left = (h - 224) // 2, (w - 224) // 2
    base = base[top:top + 224, left:left + 224] / 255.0
    overlay = (0.55 * base + 0.45 * cm.inferno(heat)[..., :3]).clip(0, 1)
    label = CLASSES[int(probs.argmax())]
    return ({c.replace("_", " "): float(p) for c, p in zip(CLASSES, probs)},
            Image.fromarray((overlay * 255).astype("uint8")),
            f"**{label.replace('_', ' ').title()}** — {ADVICE[label]}")


examples = sorted(str(p) for p in (HERE / "examples").glob("*.jpg"))
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Bean leaf photo"),
    outputs=[gr.Label(num_top_classes=3, label="Prediction"),
             gr.Image(label="Grad-CAM: where the model looked"),
             gr.Markdown()],
    examples=examples or None,
    title="🌱 LeafNet — Bean Leaf Disease Detector",
    description="EfficientNet-B0 fine-tuned on real field photos. Upload a leaf photo to get a diagnosis "
                "and a heatmap showing which regions drove the prediction.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
