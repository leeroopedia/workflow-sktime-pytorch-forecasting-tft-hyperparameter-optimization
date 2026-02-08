#!/usr/bin/env python3
"""
Train a final TFT model using the best hyperparameters from a saved Optuna study.

Usage:
    python scripts/train_best_model.py study_results.pkl
    python scripts/train_best_model.py study_results.pkl --max-epochs 100
"""

import argparse
import logging
import pickle
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor
from lightning.pytorch.loggers import TensorBoardLogger
from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.metrics import QuantileLoss

from src.data.dataset import build_dataloaders, load_and_prepare_data
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("study_path", type=str, help="Path to the pickled Optuna study")
    parser.add_argument("--config", type=str, default=None, help="YAML config for data settings")
    parser.add_argument("--max-epochs", type=int, default=100, help="Training epochs for final model")
    args = parser.parse_args()

    # Load study
    study_path = Path(args.study_path)
    if not study_path.exists():
        logger.error("Study file not found: %s", study_path)
        sys.exit(1)

    with open(study_path, "rb") as f:
        study = pickle.load(f)  # noqa: S301

    best_params = study.best_trial.params
    logger.info("Best trial #%d — val_loss=%.6f", study.best_trial.number, study.best_trial.value)
    logger.info("Hyperparameters: %s", best_params)

    # Load config for data settings
    config_path = args.config or str(_PROJECT_ROOT / "config" / "default.yaml")
    cfg = load_config(config_path)
    data_cfg = cfg.get("data", {})

    # Prepare data
    data = load_and_prepare_data()
    train_dl, val_dl, training_dataset = build_dataloaders(
        data,
        max_encoder_length=data_cfg.get("max_encoder_length", 36),
        max_prediction_length=data_cfg.get("max_prediction_length", 6),
        batch_size=data_cfg.get("batch_size", 64),
        num_workers=data_cfg.get("num_workers", 0),
    )

    # Extract hyperparameters
    gradient_clip_val = best_params.pop("gradient_clip_val", 0.1)

    # Build trainer
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="auto",
        gradient_clip_val=gradient_clip_val,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=10, mode="min"),
            LearningRateMonitor(),
        ],
        logger=TensorBoardLogger("lightning_logs", name="best_model"),
    )

    # Build model with best hyperparameters
    model = TemporalFusionTransformer.from_dataset(
        training_dataset,
        loss=QuantileLoss(),
        log_interval=10,
        log_val_interval=1,
        reduce_on_plateau_patience=3,
        **best_params,
    )
    logger.info("Model parameters: %.1fk", model.size() / 1e3)

    # Train
    logger.info("Training final model with best hyperparameters ...")
    trainer.fit(model, train_dataloaders=train_dl, val_dataloaders=val_dl)
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
