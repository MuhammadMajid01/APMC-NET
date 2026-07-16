from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from apmcnet.config import load_config
from apmcnet.data import ensure_dataset_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leakage-free stratified dataset splits.")
    parser.add_argument("--config", default="configs/apmcnet_config.json", help="Path to the JSON config.")
    args = parser.parse_args()

    config = load_config(args.config)
    class_names = ensure_dataset_splits(config.dataset, seed=config.seed)
    print(f"Prepared dataset splits under {Path(config.dataset.root) / 'splits'}")
    print(f"Detected classes: {len(class_names)}")
    for class_name in class_names:
        print(f"- {class_name}")


if __name__ == "__main__":
    main()
