from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from category_encoders import TargetEncoder
from sklearn.preprocessing import StandardScaler


LEAKAGE_COLUMNS = ["reservation_status", "reservation_status_date"]
FILL_ZERO_COLUMNS = ["agent", "company", "children"]

MONTH_TO_NUMBER = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

ONEHOT_COLUMNS = [
    "hotel",
    "meal",
    "market_segment",
    "distribution_channel",
    "deposit_type",
    "customer_type",
]
TARGET_ENCODE_COLUMNS = ["country", "reserved_room_type", "assigned_room_type"]
TARGET_COLUMN = "is_canceled"

DEFAULT_TARGET_ENCODER_PATH = r"models/encoders/target_encoder.pkl"
DEFAULT_FEATURE_SCALER_PATH = r"models/scalers/standard_scaler.pkl"


def engineer_features(
    X: pd.DataFrame,
    y: Optional[pd.Series] = None,
    is_training_dataset: bool = True,
    target_encoder_path: Optional[str | Path] = DEFAULT_TARGET_ENCODER_PATH,
    feature_scaler_path: Optional[str | Path] = DEFAULT_FEATURE_SCALER_PATH,
) -> pd.DataFrame:
    """Create the final feature dataframe from split feature and target data.

    Parameters
    ----------
    X:
        Feature dataframe after separating the target variable.
    y:
        Target values used to fit the target encoder for training data.
    is_training_dataset:
        Whether ``X`` is a training dataset. Training data fits and optionally
        saves a new target encoder; non-training data loads and uses an existing
        encoder.
    target_encoder_path:
        Path where the fitted target encoder should be saved or loaded from.
        For training datasets, pass ``None`` to skip saving it.
    feature_scaler_path:
        Path where the fitted feature scaler should be saved or loaded from.
        For training datasets, pass ``None`` to skip saving it.

    Returns
    -------
    pd.DataFrame
        Processed and scaled feature dataframe.
    """
    _validate_required_columns(X)

    model_df = X.drop(columns=LEAKAGE_COLUMNS, errors="ignore").copy()
    model_df[FILL_ZERO_COLUMNS] = model_df[FILL_ZERO_COLUMNS].fillna(0)

    model_df["total_nights"] = (
        model_df["stays_in_weekend_nights"] + model_df["stays_in_week_nights"]
    )
    model_df["total_guests"] = (
        model_df["adults"] + model_df["children"] + model_df["babies"]
    )
    model_df["arrival_date_month"] = (
        model_df["arrival_date_month"].map(MONTH_TO_NUMBER).astype("int64")
    )

    df_onehot = pd.get_dummies(
        model_df[ONEHOT_COLUMNS], columns=ONEHOT_COLUMNS, drop_first=False
    )

    if is_training_dataset:
        if y is None:
            raise ValueError("y is required when is_training_dataset=True.")
        if len(y) != len(X):
            raise ValueError("X and y must have the same number of rows.")

        target_encoder = TargetEncoder(cols=TARGET_ENCODE_COLUMNS)
        df_target_encoded = target_encoder.fit_transform(
            model_df[TARGET_ENCODE_COLUMNS], y
        )
    else:
        if target_encoder_path is None:
            raise ValueError(
                "target_encoder_path is required when is_training_dataset=False."
            )
        target_encoder = joblib.load(target_encoder_path)
        df_target_encoded = target_encoder.transform(model_df[TARGET_ENCODE_COLUMNS])

    if is_training_dataset and target_encoder_path is not None:
        target_encoder_path = Path(target_encoder_path)
        target_encoder_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(target_encoder, target_encoder_path)

    remaining_cols = [
        column
        for column in model_df.columns
        if column not in ONEHOT_COLUMNS + TARGET_ENCODE_COLUMNS
    ]

    final_df = pd.concat(
        [
            model_df[remaining_cols].reset_index(drop=True),
            df_onehot.reset_index(drop=True),
            df_target_encoded.reset_index(drop=True),
        ],
        axis=1,
    )

    return _scale_features(
        final_df,
        is_training_dataset=is_training_dataset,
        feature_scaler_path=feature_scaler_path,
    )


def _scale_features(
    final_df: pd.DataFrame,
    is_training_dataset: bool,
    feature_scaler_path: Optional[str | Path],
) -> pd.DataFrame:
    feature_columns = list(final_df.columns)

    if is_training_dataset:
        scaler = StandardScaler()
        scaled_values = scaler.fit_transform(final_df[feature_columns])

        if feature_scaler_path is not None:
            feature_scaler_path = Path(feature_scaler_path)
            feature_scaler_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(scaler, feature_scaler_path)
    else:
        if feature_scaler_path is None:
            raise ValueError(
                "feature_scaler_path is required when is_training_dataset=False."
            )

        scaler = joblib.load(feature_scaler_path)
        feature_columns = list(getattr(scaler, "feature_names_in_", feature_columns))
        final_df = final_df.reindex(columns=feature_columns, fill_value=0)
        scaled_values = scaler.transform(final_df[feature_columns])

    scaled_df = pd.DataFrame(
        scaled_values,
        columns=feature_columns,
        index=final_df.index,
    )

    return scaled_df


def _validate_required_columns(df: pd.DataFrame) -> None:
    if TARGET_COLUMN in df.columns:
        raise ValueError(
            f"{TARGET_COLUMN!r} must be passed as y, not included in the feature dataframe."
        )

    required_columns = set(
        FILL_ZERO_COLUMNS
        + ONEHOT_COLUMNS
        + TARGET_ENCODE_COLUMNS
        + [
            "stays_in_weekend_nights",
            "stays_in_week_nights",
            "adults",
            "babies",
            "arrival_date_month",
        ]
    )
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
