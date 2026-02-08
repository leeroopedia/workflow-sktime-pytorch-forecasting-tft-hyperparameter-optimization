#!/usr/bin/env python3
"""
Run TFT hyperparameter optimization with Optuna.

Usage:
    python scripts/run_optimization.py --config config/default.yaml
    python scripts/run_optimization.py --help
    python scripts/run_optimization.py --n-trials 50 --max-epochs 20
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure the project root is on sys.path so ``src`` is importable.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.dataset import build_dataloaders, load_and_prepare_data
from src.optimization.optimizer import run_optimization
from src.utils.config import load_config
from src.utils.results import print_study_summary, save_study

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
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    # Allow CLI overrides for common parameters
    parser.add_argument("--n-trials", type=int, default=None, help="Number of Optuna trials")
    parser.add_argument("--max-epochs", type=int, default=None, help="Max epochs per trial")
    parser.add_argument("--timeout", type=float, default=None, help="Total timeout in seconds")
    parser.add_argument("--batch-size", type=int, default=None, help="DataLoader batch size")
    parser.add_argument("--use-lr-finder", action="store_true", default=None, help="Enable LR finder per trial")
    parser.add_argument("--study-path", type=str, default=None, help="Path to save the Optuna study pickle")
    args = parser.parse_args()

    # ── Load config ───────────────────────────────────────────────────────
    config_path = args.config or str(_PROJECT_ROOT / "config" / "default.yaml")
    cfg = load_config(config_path)
    data_cfg = cfg.get("data", {})
    search_cfg = cfg.get("search_space", {})
    opt_cfg = cfg.get("optimization", {})
    out_cfg = cfg.get("output", {})

    # CLI overrides take precedence
    if args.n_trials is not None:
        opt_cfg["n_trials"] = args.n_trials
    if args.max_epochs is not None:
        opt_cfg["max_epochs"] = args.max_epochs
    if args.timeout is not None:
        opt_cfg["timeout"] = args.timeout
    if args.batch_size is not None:
        data_cfg["batch_size"] = args.batch_size
    if args.use_lr_finder is not None:
        opt_cfg["use_learning_rate_finder"] = args.use_lr_finder
    study_path = args.study_path or out_cfg.get("study_path", "study_results.pkl")

    # ── Step 1: Data Preparation ──────────────────────────────────────────
    logger.info("Step 1/4 — Data preparation and DataLoader construction")
    data = load_and_prepare_data()
    train_dl, val_dl, training_dataset = build_dataloaders(
        data,
        max_encoder_length=data_cfg.get("max_encoder_length", 36),
        max_prediction_length=data_cfg.get("max_prediction_length", 6),
        batch_size=data_cfg.get("batch_size", 64),
        num_workers=data_cfg.get("num_workers", 0),
    )

    # ── Step 2 & 3: Search Space + Optimization Execution ────────────────
    logger.info("Step 2/4 — Search space configuration")
    logger.info("Step 3/4 — Optimization execution")
    study = run_optimization(
        train_dl,
        val_dl,
        model_path=out_cfg.get("model_path", "optuna_checkpoints"),
        log_dir=out_cfg.get("log_dir", "lightning_logs"),
        n_trials=opt_cfg.get("n_trials", 200),
        max_epochs=opt_cfg.get("max_epochs", 50),
        timeout=opt_cfg.get("timeout", 28800.0),
        use_learning_rate_finder=opt_cfg.get("use_learning_rate_finder", False),
        gradient_clip_val_range=tuple(search_cfg.get("gradient_clip_val_range", [0.01, 1.0])),
        hidden_size_range=tuple(search_cfg.get("hidden_size_range", [8, 128])),
        hidden_continuous_size_range=tuple(search_cfg.get("hidden_continuous_size_range", [8, 128])),
        attention_head_size_range=tuple(search_cfg.get("attention_head_size_range", [1, 4])),
        dropout_range=tuple(search_cfg.get("dropout_range", [0.1, 0.3])),
        learning_rate_range=tuple(search_cfg.get("learning_rate_range", [0.001, 0.1])),
        limit_train_batches=opt_cfg.get("limit_train_batches", 30),
        reduce_on_plateau_patience=opt_cfg.get("reduce_on_plateau_patience", 4),
    )

    # ── Step 4: Results Analysis ──────────────────────────────────────────
    logger.info("Step 4/4 — Results analysis and model selection")
    print_study_summary(study)
    save_study(study, study_path)

    logger.info("Done. Use the best parameters to train a final production model.")


if __name__ == "__main__":
    main()
