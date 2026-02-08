"""
Data loading, feature engineering, and TimeSeriesDataSet construction.

Prepares the Stallion demand dataset for TFT training/validation and builds
PyTorch DataLoaders required by ``optimize_hyperparameters``.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd
from pytorch_forecasting import GroupNormalizer, TimeSeriesDataSet
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

# Holiday / special-day columns present in the Stallion dataset.
SPECIAL_DAYS = [
    "easter_day",
    "good_friday",
    "new_year",
    "christmas",
    "labor_day",
    "independence_day",
    "revolution_day_memorial",
    "regional_games",
    "fifa_u_17_world_cup",
    "football_gold_cup",
    "beer_capital",
    "music_fest",
]


def load_and_prepare_data() -> pd.DataFrame:
    """Download the Stallion dataset and apply feature engineering.

    Returns:
        pd.DataFrame: Feature-engineered dataframe ready for dataset construction.
    """
    from pytorch_forecasting.data.examples import get_stallion_data

    logger.info("Loading Stallion demand dataset ...")
    data = get_stallion_data()

    # Feature engineering
    data["month"] = data.date.dt.month.astype("str").astype("category")
    data["log_volume"] = np.log(data.volume + 1e-8)

    data["time_idx"] = data["date"].dt.year * 12 + data["date"].dt.month
    data["time_idx"] -= data["time_idx"].min()

    data["avg_volume_by_sku"] = data.groupby(
        ["time_idx", "sku"], observed=True
    ).volume.transform("mean")
    data["avg_volume_by_agency"] = data.groupby(
        ["time_idx", "agency"], observed=True
    ).volume.transform("mean")

    data[SPECIAL_DAYS] = (
        data[SPECIAL_DAYS]
        .apply(lambda x: x.map({0: "", 1: x.name}))
        .astype("category")
    )

    logger.info("Feature engineering complete — %d rows, %d columns", len(data), len(data.columns))
    return data


def build_dataloaders(
    data: pd.DataFrame,
    max_encoder_length: int = 36,
    max_prediction_length: int = 6,
    batch_size: int = 64,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, TimeSeriesDataSet]:
    """Construct training and validation DataLoaders from the prepared dataframe.

    Args:
        data: Feature-engineered Stallion dataframe.
        max_encoder_length: History window for the encoder.
        max_prediction_length: Forecast horizon for the decoder.
        batch_size: Mini-batch size.
        num_workers: DataLoader worker processes.

    Returns:
        Tuple of (train_dataloader, val_dataloader, training_dataset).
    """
    training_cutoff = data["time_idx"].max() - max_prediction_length

    logger.info(
        "Building TimeSeriesDataSet  (encoder=%d, decoder=%d, cutoff=%d)",
        max_encoder_length,
        max_prediction_length,
        training_cutoff,
    )

    training = TimeSeriesDataSet(
        data[lambda x: x.time_idx <= training_cutoff],
        time_idx="time_idx",
        target="volume",
        group_ids=["agency", "sku"],
        min_encoder_length=max_encoder_length // 2,
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
        static_categoricals=["agency", "sku"],
        static_reals=["avg_population_2017", "avg_yearly_household_income_2017"],
        time_varying_known_categoricals=["special_days", "month"],
        variable_groups={"special_days": SPECIAL_DAYS},
        time_varying_known_reals=["time_idx", "price_regular", "discount_in_percent"],
        time_varying_unknown_categoricals=[],
        time_varying_unknown_reals=[
            "volume",
            "log_volume",
            "industry_volume",
            "soda_volume",
            "avg_max_temp",
            "avg_volume_by_agency",
            "avg_volume_by_sku",
        ],
        target_normalizer=GroupNormalizer(
            groups=["agency", "sku"], transformation="softplus", center=False
        ),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training, data, predict=True, stop_randomization=True
    )

    train_dataloader = training.to_dataloader(
        train=True, batch_size=batch_size, num_workers=num_workers
    )
    val_dataloader = validation.to_dataloader(
        train=False, batch_size=batch_size, num_workers=num_workers
    )

    logger.info(
        "DataLoaders ready — train batches: %d, val batches: %d",
        len(train_dataloader),
        len(val_dataloader),
    )
    return train_dataloader, val_dataloader, training
