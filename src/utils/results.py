"""Utilities for analysing and persisting Optuna study results."""

import logging
import pickle
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def save_study(study: Any, path: str | Path) -> Path:
    """Serialize an Optuna study to disk with pickle.

    Args:
        study: The completed ``optuna.Study`` object.
        path: Destination file path.

    Returns:
        The resolved path the study was written to.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(study, f)
    logger.info("Study saved to %s", path)
    return path


def print_study_summary(study: Any) -> None:
    """Print a human-readable summary of the completed Optuna study.

    Args:
        study: The completed ``optuna.Study`` object.
    """
    print("\n" + "=" * 60)
    print("  OPTIMIZATION RESULTS")
    print("=" * 60)
    print(f"  Total trials:      {len(study.trials)}")
    print(f"  Best trial:        #{study.best_trial.number}")
    print(f"  Best val_loss:     {study.best_trial.value:.6f}")
    print()
    print("  Best hyperparameters:")
    for key, value in study.best_trial.params.items():
        if isinstance(value, float):
            print(f"    {key:30s} = {value:.6g}")
        else:
            print(f"    {key:30s} = {value}")
    print("=" * 60 + "\n")
