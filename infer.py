from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from apmcnet.config import load_config
from apmcnet.data import build_transforms
from apmcnet.model import APMCNet
from apmcnet.utils import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Run APMC-Net inference on a single image.")
    parser.add_argument("--config", default="configs/apmcnet_config.json", help="Path to the JSON config.")
    parser.add_argument("--checkpoint", required=True, help="Path to a saved checkpoint.")
    parser.add_argument("--image", required=True, help="Path to the input image.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of predictions to return.")
    args = parser.parse_args()

    config = load_config(args.config)
    device = resolve_device()

    checkpoint = torch.load(args.checkpoint, map_location=device)
    class_names = checkpoint.get("class_names")
    if class_names is None:
        raise RuntimeError("The checkpoint does not contain class names.")

    config.model.num_classes = len(class_names)
    model = APMCNet(config.model).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = build_transforms(config.dataset.image_size, train=False)
    image = Image.open(args.image).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)["logits"]
        probabilities = torch.softmax(logits, dim=1)[0]
        scores, indices = torch.topk(probabilities, k=min(args.top_k, probabilities.numel()))

    predictions = [
        {
            "class_name": class_names[index],
            "probability": round(float(score), 6),
        }
        for score, index in zip(scores.cpu().tolist(), indices.cpu().tolist(), strict=False)
    ]
    print(json.dumps(predictions, indent=2))


if __name__ == "__main__":
    main()
