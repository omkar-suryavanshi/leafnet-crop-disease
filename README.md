# 🌱 LeafNet — Bean Leaf Disease Detection

Classifies bean leaf photos as **healthy**, **angular leaf spot** or **bean rust** using transfer learning
on EfficientNet-B0, and explains each prediction with a **Grad-CAM heatmap**. Includes a Gradio web demo.

![Grad-CAM example](results/gradcam_example.png)

## Results (test set, 128 unseen images)

| Strategy | Trainable params | Val acc | **Test acc** | Train time (RTX 3060) |
|---|---:|---:|---:|---:|
| Linear probe (frozen backbone) | 3.8 K | 88.0% | 81.2% | 3.8 min |
| **Full fine-tune** | 4.0 M | 98.5% | **97.7%** | 6.2 min |

Per-class (fine-tuned): angular leaf spot F1 0.965 · bean rust F1 0.966 · healthy F1 1.000.
CPU inference: **~57 ms / image**, model size 16 MB.

![Confusion matrix](results/confusion_matrix.png)
![Training curves](results/training_curves.png)

**Takeaway:** ImageNet features alone (linear probe) reach 81%, but leaf-disease texture is different
enough from ImageNet that fine-tuning the whole network adds **+16.5 points**.

## Data

[Beans dataset](https://huggingface.co/datasets/AI-Lab-Makerere/beans) — real field photos taken with
smartphones in Uganda, annotated by the National Crops Resources Research Institute and Makerere AI Lab.
Splits: 1,034 train / 133 validation / 128 test. Downloaded automatically.

## How it works

1. **Augmentation:** random resized crops, flips, rotation and colour jitter to mimic different field conditions.
2. **Transfer learning:** EfficientNet-B0 pretrained on ImageNet; new 3-class head.
3. **Training:** AdamW, one-cycle LR schedule (backbone LR 5× lower than head), label smoothing 0.1,
   mixed-precision on GPU. Best epoch chosen on **validation**; test set used once.
4. **Explainability:** Grad-CAM on the last convolutional block shows which leaf regions drove the prediction.

## Run it

```bash
pip install -r requirements.txt
python save_examples.py      # demo example images
python train.py --epochs 15  # ~10 min on a laptop GPU; writes results/
python app.py                # http://127.0.0.1:7860
```

## Project structure

```
leafnet/data.py    dataset wrapper + augmentations
leafnet/model.py   EfficientNet-B0 builder + Grad-CAM
train.py           trains & compares both strategies, saves metrics/plots
app.py             Gradio demo with heatmap overlay
results/           metrics.json, confusion_matrix.png, training_curves.png, model.pt
```

## Limitations & next steps

- Small test set (128 images) — accuracy has roughly ±3% uncertainty.
- Photos come from one region; performance on other varieties/lighting is untested.
- Next: test-time augmentation, export to ONNX/TFLite for an offline phone app, add more crops (PlantVillage).
