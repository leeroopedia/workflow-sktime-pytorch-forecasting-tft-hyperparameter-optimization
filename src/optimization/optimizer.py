"""
High-level wrapper around ``optimize_hyperparameters`` from pytorch-forecasting.

Accepts a config dict (parsed from YAML) and pre-built DataLoaders, runs the
Optuna study, and returns the completed study object.
"""

import logging
from typing import Any

from pytorch_forecasting.models.temporal_fusion_transformer.tuning import (
    optimize_hyperparameters,
)
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


def run_optimization(
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    *,
    model_path: str = "optuna_checkpoints",
    log_dir: str = "lightning_logs",
    n_trials: int = 200,
    max_epochs: int = 50,
    timeout: float = 28800.0,
    use_learning_rate_finder: bool = False,
    gradient_clip_val_range: tuple[float, float] = (0.01, 1.0),
    hidden_size_range: tuple[int, int] = (8, 128),
    hidden_continuous_size_range: tuple[int, int] = (8, 128),
    attention_head_size_range: tuple[int, int] = (1, 4),
    dropout_range: tuple[float, float] = (0.1, 0.3),
    learning_rate_range: tuple[float, float] = (0.001, 0.1),
    limit_train_batches: int = 30,
    reduce_on_plateau_patience: int = 4,
    extra_kwargs: dict[str, Any] | None = None,
) -> Any:
    """Run the Optuna hyperparameter search for the TFT.

    This is a thin convenience wrapper that translates a flat configuration
    into the keyword arguments expected by
    :func:`pytorch_forecasting.models.temporal_fusion_transformer.tuning.optimize_hyperparameters`.

    Args:
        train_dataloader: Training DataLoader backed by a TimeSeriesDataSet.
        val_dataloader: Validation DataLoader backed by a TimeSeriesDataSet.
        model_path: Directory for per-trial model checkpoints.
        log_dir: TensorBoard log directory.
        n_trials: Number of Optuna trials.
        max_epochs: Maximum epochs per trial.
        timeout: Total timeout in seconds.
        use_learning_rate_finder: Whether to run the LR finder per trial.
        gradient_clip_val_range: Gradient clipping search range (log-uniform).
        hidden_size_range: Hidden size search range.
        hidden_continuous_size_range: Hidden continuous size search range.
        attention_head_size_range: Attention head count search range.
        dropout_range: Dropout search range.
        learning_rate_range: Learning rate search range.
        limit_train_batches: Number of training batches per epoch.
        reduce_on_plateau_patience: ReduceOnPlateau patience for the scheduler.
        extra_kwargs: Additional keyword arguments forwarded to the TFT constructor.

    Returns:
        optuna.Study: The completed Optuna study.
    """
    logger.info(
        "Starting hyperparameter optimization — %d trials, %d max epochs, %.0fs timeout",
        n_trials,
        max_epochs,
        timeout,
    )

    study = optimize_hyperparameters(
        train_dataloader,
        val_dataloader,
        model_path=model_path,
        log_dir=log_dir,
        n_trials=n_trials,
        max_epochs=max_epochs,
        timeout=timeout,
        use_learning_rate_finder=use_learning_rate_finder,
        gradient_clip_val_range=tuple(gradient_clip_val_range),
        hidden_size_range=tuple(hidden_size_range),
        hidden_continuous_size_range=tuple(hidden_continuous_size_range),
        attention_head_size_range=tuple(attention_head_size_range),
        dropout_range=tuple(dropout_range),
        learning_rate_range=tuple(learning_rate_range),
        trainer_kwargs=dict(limit_train_batches=limit_train_batches),
        reduce_on_plateau_patience=reduce_on_plateau_patience,
        **(extra_kwargs or {}),
    )

    logger.info("Optimization complete — best val_loss: %.6f", study.best_trial.value)
    logger.info("Best hyperparameters: %s", study.best_trial.params)
    return study
