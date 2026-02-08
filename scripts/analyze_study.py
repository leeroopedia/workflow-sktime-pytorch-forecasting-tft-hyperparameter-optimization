#!/usr/bin/env python3
"""
Load a saved Optuna study and display results / visualisations.

Usage:
    python scripts/analyze_study.py study_results.pkl
    python scripts/analyze_study.py study_results.pkl --plot
"""

import argparse
import logging
import pickle
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.results import print_study_summary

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
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate Optuna visualisation plots (requires optuna[visualization])",
    )
    args = parser.parse_args()

    study_path = Path(args.study_path)
    if not study_path.exists():
        logger.error("Study file not found: %s", study_path)
        sys.exit(1)

    with open(study_path, "rb") as f:
        study = pickle.load(f)  # noqa: S301

    print_study_summary(study)

    if args.plot:
        try:
            from optuna.visualization import (
                plot_optimization_history,
                plot_param_importances,
            )

            fig_history = plot_optimization_history(study)
            fig_history.show()

            fig_importance = plot_param_importances(study)
            fig_importance.show()
        except ImportError:
            logger.warning(
                "Optuna visualization extras not installed. "
                "Install with: pip install optuna[visualization]"
            )


if __name__ == "__main__":
    main()
