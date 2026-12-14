"""Train EdgeNet and RefineNet with PyTorch Lightning."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import lightning as L
import torch
import yaml
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from src.data.dataset import EdgeGraphDataModule, MeshDataModule, RefineDataModule
from src.train.lit_module import EdgeNetLitModule, RefineNetLitModule, load_edge_module, make_edge_score_fn
from src.utils import load_yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _build_trainer(cfg: dict[str, Any], ckpt_dir: Path, monitor: str | None, args) -> tuple[L.Trainer, ModelCheckpoint]:
    """Creates the callbacks and the Trainer shared by both stages."""
    training = cfg["training"]
    checkpoint = ModelCheckpoint(
        dirpath=ckpt_dir, filename="best", monitor=monitor, mode="min", save_top_k=1, save_last=True, verbose=False
    )
    callbacks = [checkpoint, LearningRateMonitor(logging_interval="epoch")]
    if monitor is not None and training.get("early_stopping_patience"):
        callbacks.append(EarlyStopping(monitor=monitor, patience=training["early_stopping_patience"], verbose=False))

    precision = training.get("precision", "32-true")
    if precision == "bf16-mixed" and not torch.cuda.is_available():
        precision = "32-true"

    kwargs: dict[str, Any] = {
        "max_epochs": training["epochs"],
        "accelerator": "auto",
        "devices": 1,
        "precision": precision,
        "accumulate_grad_batches": training.get("accumulate_grad_batches", 1),
        "gradient_clip_val": training.get("gradient_clip_val", 1.0),
        "callbacks": callbacks,
        "logger": CSVLogger(save_dir=str(ckpt_dir), name="logs"),
        "default_root_dir": ckpt_dir,
        "num_sanity_val_steps": 0,
        "limit_val_batches": 0.0 if monitor is None else 1.0,
        "fast_dev_run": args.fast_dev_run,
    }
    if not args.fast_dev_run:
        if args.limit_train_batches is not None:
            kwargs["limit_train_batches"] = args.limit_train_batches
        if args.limit_val_batches is not None:
            kwargs["limit_val_batches"] = args.limit_val_batches
    return L.Trainer(**kwargs), checkpoint


def _prepare(cfg: dict[str, Any], args) -> tuple[Path, Path, MeshDataModule]:
    """Resolves paths, saves the config, seeds, and builds the mesh split."""
    data_cfg, model_cfg = cfg["data"], cfg["model"]
    processed_dir = Path(args.processed_dir or data_cfg["processed_dir"])
    ckpt_dir = Path(args.output_dir or model_cfg["output_dir"]) / (args.model_name or model_cfg["name"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with open(ckpt_dir / "config.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(cfg, file, sort_keys=False)

    L.seed_everything(cfg["seed"], workers=True)
    torch.set_float32_matmul_precision("high")
    mesh_dm = MeshDataModule(processed_dir, data_cfg.get("val_split", 0.1), data_cfg.get("num_workers", 0), cfg["seed"])
    mesh_dm.setup()
    return processed_dir, ckpt_dir, mesh_dm


def _fit(module: L.LightningModule, datamodule: L.LightningDataModule, cfg, args, ckpt_dir: Path, monitor) -> Path:
    trainer, checkpoint = _build_trainer(cfg, ckpt_dir, monitor, args)
    trainer.fit(module, datamodule=datamodule)
    return Path(checkpoint.best_model_path) if checkpoint.best_model_path else ckpt_dir / "last.ckpt"


def _monitor(mesh_dm: MeshDataModule) -> str | None:
    return "val_loss" if mesh_dm.val_items else None


def train_edge(cfg: dict[str, Any], args) -> Path:
    """Trains EdgeNet and returns the best checkpoint path."""
    processed_dir, ckpt_dir, mesh_dm = _prepare(cfg, args)
    data, model, training = cfg["data"], cfg["model"], cfg["training"]
    datamodule = EdgeGraphDataModule(
        mesh_dm.train_items,
        mesh_dm.val_items,
        labels_per_graph=data["labels_per_graph"],
        keeps=tuple(data["keeps"]),
        cache_dir=Path(data["cache_dir"]),
        num_workers=data.get("num_workers", 0),
        seed=cfg["seed"],
    )
    module = EdgeNetLitModule(
        hidden=model["hidden"],
        layers=model["layers"],
        lr=training["lr"],
        weight_decay=training["weight_decay"],
        max_epochs=training["epochs"],
        rank_margin=training.get("rank_margin", 0.1),
        rank_samples=training.get("rank_samples", 4096),
    )
    logger.info("Training EdgeNet on %s", processed_dir)
    return _fit(module, datamodule, cfg, args, ckpt_dir, _monitor(mesh_dm))


def train_refine(cfg: dict[str, Any], args) -> Path:
    """Trains RefineNet with a frozen EdgeNet scorer and returns the checkpoint path."""
    processed_dir, ckpt_dir, mesh_dm = _prepare(cfg, args)
    data, model, training = cfg["data"], cfg["model"], cfg["training"]
    edge_weights = Path(args.edge_weights or data["edge_weights"])
    datamodule = RefineDataModule(
        mesh_dm.train_items,
        mesh_dm.val_items,
        make_edge_score_fn(load_edge_module(edge_weights)),
        keeps=tuple(data["keeps"]),
        val_keeps=tuple(data.get("val_keeps", [data["keeps"][0]])),
        min_faces=data.get("min_faces", 4),
        ref_radius=data["ref_radius"],
        num_workers=data.get("num_workers", 0),
    )
    module = RefineNetLitModule(
        hidden=model["hidden"],
        layers=model["layers"],
        lr=training["lr"],
        weight_decay=training["weight_decay"],
        max_epochs=training["epochs"],
        num_samples=training.get("num_samples", 5000),
        knn_chunk=training.get("knn_chunk", 2048),
        lambda_chamfer=training.get("lambda_chamfer", 10.0),
        lambda_normal=training.get("lambda_normal", 0.05),
        lambda_smooth=training.get("lambda_smooth", 0.5),
        lambda_flip=training.get("lambda_flip", 1.0),
        lambda_crease=training.get("lambda_crease", 1.0),
    )
    logger.info("Training RefineNet with EdgeNet %s on %s", edge_weights, processed_dir)
    return _fit(module, datamodule, cfg, args, ckpt_dir, _monitor(mesh_dm))


def main() -> None:
    """CLI entry point: train either the edge scorer or the vertex refiner."""
    parser = argparse.ArgumentParser(description="Train the neural mesh compression models.")
    parser.add_argument("--stage", choices=["edge", "refine"], required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--edge-weights", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--precision", type=str, default=None)
    parser.add_argument("--limit-train-batches", type=float, default=None)
    parser.add_argument("--limit-val-batches", type=float, default=None)
    parser.add_argument("--fast-dev-run", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config or Path(f"src/train/config_{args.stage}.yaml"))
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.precision is not None:
        cfg["training"]["precision"] = args.precision

    ckpt = train_edge(cfg, args) if args.stage == "edge" else train_refine(cfg, args)
    logger.info("%s checkpoint: %s", args.stage, ckpt)


if __name__ == "__main__":
    main()
