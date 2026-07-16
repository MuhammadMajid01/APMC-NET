from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from apmcnet.config import load_config
from apmcnet.data import build_dataloaders, ensure_dataset_splits
from apmcnet.engine import evaluate, train_one_epoch
from apmcnet.model import APMCNet
from apmcnet.utils import (
    EarlyStopping,
    create_run_dir,
    resolve_device,
    save_checkpoint,
    save_config,
    save_json,
    set_seed,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train APMC-Net.")
    parser.add_argument("--config", default="configs/apmcnet_config.json", help="Path to the JSON config.")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config.seed)
    class_names = ensure_dataset_splits(config.dataset, seed=config.seed)
    config.model.num_classes = len(class_names)

    loaders, class_names = build_dataloaders(config.dataset, batch_size=config.training.batch_size)
    device = resolve_device()
    model = APMCNet(config.model).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.training.scheduler_t_max or config.training.epochs,
    )
    scaler = torch.amp.GradScaler(enabled=config.training.amp and device.type == "cuda")
    early_stopping = EarlyStopping(patience=config.training.early_stopping_patience)

    run_dir = create_run_dir(config.output_dir)
    save_config(run_dir / "config_snapshot.json", config)
    save_json(run_dir / "class_names.json", {"class_names": class_names})

    best_val_loss = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, config.training.epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            loader=loaders["train"],
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            training_cfg=config.training,
            model_cfg=config.model,
        )
        val_metrics = evaluate(
            model=model,
            loader=loaders["val"],
            device=device,
            training_cfg=config.training,
            model_cfg=config.model,
        )
        scheduler.step()

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": round(train_metrics["loss"], 6),
            "val_loss": round(float(val_metrics["loss"]), 6),
            "val_accuracy": round(float(val_metrics["accuracy"]), 6),
            "val_precision": round(float(val_metrics["precision"]), 6),
            "val_recall": round(float(val_metrics["recall"]), 6),
            "val_f1": round(float(val_metrics["f1"]), 6),
            "val_mcc": round(float(val_metrics["mcc"]), 6),
        }
        history.append(epoch_metrics)
        print(epoch_metrics)

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": config,
            "class_names": class_names,
        }
        save_checkpoint(run_dir / "last.pt", checkpoint)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = float(val_metrics["loss"])
            save_checkpoint(run_dir / "best.pt", checkpoint)

        if early_stopping.step(float(val_metrics["loss"])):
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    save_json(run_dir / "history.json", {"history": history})
    print(f"Training artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()
