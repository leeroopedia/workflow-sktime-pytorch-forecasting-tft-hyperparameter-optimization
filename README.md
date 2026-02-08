# TFT Hyperparameter Optimization

> Automated hyperparameter tuning for the Temporal Fusion Transformer using Optuna, with integrated learning rate finding and successive halving pruning.

## Overview

### What is this?

This workflow automates the process of finding the best hyperparameters for a [Temporal Fusion Transformer](https://arxiv.org/abs/1912.09363) (TFT) time series forecasting model. Instead of manually testing different model configurations, it uses [Optuna](https://optuna.readthedocs.io/) to systematically search over hidden sizes, attention heads, dropout rates, and other key settings — then tells you which combination works best.

### Why use this?

Tuning a TFT by hand is tedious and unreliable. The model has several interacting hyperparameters (hidden size, attention heads, dropout, gradient clipping, learning rate) that strongly affect forecast quality. This workflow:

- **Searches efficiently** — Optuna's successive halving pruner terminates bad configurations early, spending compute only on promising ones.
- **Finds better learning rates** — An optional per-trial learning rate finder uses LOWESS smoothing on the loss curve to pick the optimal LR automatically.
- **Saves everything** — Each trial logs to TensorBoard and saves model checkpoints, so you can inspect and compare results after the fact.

### When to use this?

Use this workflow when:

- Default TFT hyperparameters produce unsatisfactory forecasts on your dataset.
- You are preparing a model for production deployment and need validated hyperparameters.
- You want to understand how sensitive your model is to different architectural choices.

**Example use cases:**

- Tuning a demand forecasting model on retail sales data before deployment.
- Comparing TFT configurations for energy load forecasting.
- Running a hyperparameter sweep as part of a model development pipeline.

---

## Quick Start

### Prerequisites

- Python 3.10+
- GPU recommended (CPU works but trials will be slow)
- ~2 GB RAM minimum; more if your dataset is large

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-sktime-pytorch-forecasting-tft-hyperparameter-optimization.git
cd workflow-sktime-pytorch-forecasting-tft-hyperparameter-optimization
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run with default configuration (200 trials on the Stallion dataset)
python scripts/run_optimization.py --config config/default.yaml

# Quick test run with fewer trials
python scripts/run_optimization.py --n-trials 10 --max-epochs 5

# Analyze results after optimization completes
python scripts/analyze_study.py study_results.pkl

# Train a final model using the best hyperparameters
python scripts/train_best_model.py study_results.pkl
```

---

## Project Structure

```
workflow-sktime-pytorch-forecasting-tft-hyperparameter-optimization/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Search space, optimization, and data settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py            # Data loading, feature engineering, DataLoader construction
│   ├── optimization/
│   │   ├── __init__.py
│   │   └── optimizer.py          # Wrapper around optimize_hyperparameters()
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loader
│       └── results.py            # Study serialization and summary printing
├── scripts/
│   ├── run_optimization.py       # Main entry point — runs the full optimization pipeline
│   ├── analyze_study.py          # Load and inspect a saved Optuna study
│   └── train_best_model.py       # Train a final TFT with the best hyperparameters
└── tests/
    ├── __init__.py
    └── test_config.py            # Config loading smoke tests
```

**Why this structure?**
This is a hyperparameter optimization workflow with a clear four-step pipeline: data prep, search space definition, optimization execution, and results analysis. The `src/` package separates data handling from optimization logic and utilities, while `scripts/` provides distinct entry points for each phase of the workflow (run, analyze, retrain). Configuration lives in `config/` so you can maintain different search profiles without modifying code.

---

## Configuration

All settings are controlled via `config/default.yaml`. Create copies for different experiments:

```bash
cp config/default.yaml config/my_experiment.yaml
python scripts/run_optimization.py --config config/my_experiment.yaml
```

### Key Parameters

| Parameter | Section | Description | Default |
|-----------|---------|-------------|---------|
| `max_encoder_length` | `data` | History window (timesteps) | `36` |
| `max_prediction_length` | `data` | Forecast horizon (timesteps) | `6` |
| `batch_size` | `data` | Mini-batch size | `64` |
| `hidden_size_range` | `search_space` | Model capacity search range | `[8, 128]` |
| `attention_head_size_range` | `search_space` | Multi-head attention heads | `[1, 4]` |
| `dropout_range` | `search_space` | Regularization strength | `[0.1, 0.3]` |
| `gradient_clip_val_range` | `search_space` | Gradient clipping (log-uniform) | `[0.01, 1.0]` |
| `learning_rate_range` | `search_space` | LR search range | `[0.001, 0.1]` |
| `n_trials` | `optimization` | Number of Optuna trials | `200` |
| `max_epochs` | `optimization` | Max epochs per trial | `50` |
| `timeout` | `optimization` | Total timeout in seconds | `28800` (8h) |
| `use_learning_rate_finder` | `optimization` | LR finder per trial | `false` |
| `limit_train_batches` | `optimization` | Batches per epoch (speed vs accuracy) | `30` |

CLI flags override config values:

```bash
python scripts/run_optimization.py --config config/default.yaml --n-trials 50 --max-epochs 20
```

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Data Preparation

The workflow uses the Stallion demand dataset (downloaded automatically on first run). Feature engineering creates time indices, log-transformed volumes, per-group averages, and special day encodings. The data is split into training and validation sets via a temporal cutoff.

To use your own data, modify `src/data/dataset.py` to return a DataFrame compatible with the `TimeSeriesDataSet` constructor.

#### 2. Search Space Configuration

Edit `config/default.yaml` under the `search_space` section. Each range is a `[min, max]` pair. Wider ranges explore more but need more trials. Start narrow if you have some intuition about good values.

#### 3. Optimization Execution

```bash
python scripts/run_optimization.py --config config/default.yaml
```

Each trial:
1. Samples hyperparameters from the configured ranges.
2. Creates a TFT model with those hyperparameters.
3. Optionally runs the learning rate finder (LOWESS-smoothed loss curve analysis).
4. Trains for up to `max_epochs` with early stopping.
5. Reports validation loss to Optuna for trial ranking.
6. May be pruned early by successive halving if underperforming.

Monitor progress with TensorBoard:

```bash
tensorboard --logdir lightning_logs/
```

#### 4. Results Analysis

```bash
# Print summary
python scripts/analyze_study.py study_results.pkl

# With Optuna visualization plots
python scripts/analyze_study.py study_results.pkl --plot
```

#### 5. Train Final Model

Use the best hyperparameters to train a production model:

```bash
python scripts/train_best_model.py study_results.pkl --max-epochs 100
```

### Advanced Options

- **Resume a study**: Save and reload the pickle to continue from where you left off.
- **Custom pruner**: Modify `src/optimization/optimizer.py` to pass a different Optuna pruner.
- **Learning rate finder**: Enable with `--use-lr-finder` for potentially better per-trial LR selection (adds overhead).

---

## Development

### Running Tests

```bash
pytest tests/
```

### Code Style

The codebase uses type hints throughout. Format with:

```bash
ruff check src/ scripts/ tests/
ruff format src/ scripts/ tests/
```

---

## References

- [pytorch-forecasting](https://github.com/sktime/pytorch-forecasting) — Source library for TFT and `optimize_hyperparameters`
- [Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting](https://arxiv.org/abs/1912.09363) — Original TFT paper (Lim et al., 2021)
- [Optuna: A Next-generation Hyperparameter Optimization Framework](https://arxiv.org/abs/1907.10902) — Optuna paper (Akiba et al., 2019)
- [PyTorch Forecasting Documentation](https://pytorch-forecasting.readthedocs.io)

---

## License

This project is provided under the [MIT License](https://opensource.org/licenses/MIT).
