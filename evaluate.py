from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from apmcnet.config import load_config
from apmcnet.data import build_dataloaders, confusion_matrix_to_csv, ensure_dataset_splits
from apmcnet.engine import evaluate
from apmcnet.model import APMCNet
from apmcnet.utils import resolve_device, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate APMC-Net.")
    parser.add_argument("--config", default="configs/apmcnet_config.json", help="Path to the JSON config.")
    parser.add_argument("--checkpoint", required=True, help="Path to a saved checkpoint.")
    parser.add_argument("--split", choices=["val", "test"], default="test", help="Dataset split to evaluate.")
    args = parser.parse_args()

    config = load_config(args.config)
    class_names = ensure_dataset_splits(config.dataset, seed=config.seed)
    config.model.num_classes = len(class_names)

    loaders, _ = build_dataloaders(config.dataset, batch_size=config.training.batch_size)
    device = resolve_device()
    model = APMCNet(config.model).to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if "class_names" in checkpoint:
        class_names = checkpoint["class_names"]

    metrics = evaluate(
        model=model,
        loader=loaders[args.split],
        device=device,
        training_cfg=config.training,
        model_cfg=config.model,
    )

    output_dir = Path(args.checkpoint).resolve().parent / f"evaluation_{args.split}"
    output_dir.mkdir(parents=True, exist_ok=True)

    confusion_matrix_to_csv(output_dir / "confusion_matrix.csv", metrics["confusion_matrix"], class_names)
    serializable_metrics = {
        key: (value.tolist() if hasattr(value, "tolist") else value)
        for key, value in metrics.items()
    }
    save_json(output_dir / "metrics.json", serializable_metrics)

    printable = {key: value for key, value in serializable_metrics.items() if key != "confusion_matrix"}
    print(json.dumps(printable, indent=2))
    print(f"Saved evaluation artifacts to {output_dir}")


if __name__ == "__main__":
    main()
