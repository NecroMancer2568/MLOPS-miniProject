"""
src/clean.py

Robust data sanitation and preprocessing pipelines for MP076 (ATM Cash Demand - Nagpur).
Addresses the three validated dataset defects identified during the exploratory audit:
1. Sentinel Value: Replaces placeholder -999 in nearby_shops with median of valid counts.
2. Unit Inconsistency: Scales avg_ticket_rs recorded in thousand rupees back to rupees (x1000).
3. Target Typos: Corrects order-of-magnitude keying errors in withdrawal_thousand_rs (>1000 divided by 10).
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def clean_nearby_shops(
    df: pd.DataFrame,
    sentinel: int = -999,
    imputed_value: Optional[float] = None,
) -> Tuple[pd.DataFrame, float]:
    """
    Sanitize nearby_shops by replacing missing sentinel codes (-999).
    Uses the rounded median of non-negative valid observations if imputed_value is None.
    """
    cleaned = df.copy()
    col = "nearby_shops"
    if col not in cleaned.columns:
        return cleaned, (imputed_value if imputed_value is not None else 0.0)

    # Compute baseline median on valid observed values (non-sentinel)
    is_valid = cleaned[col] >= 0
    if imputed_value is None:
        if is_valid.any():
            imputed_value = float(np.round(cleaned.loc[is_valid, col].median()))
        else:
            imputed_value = 0.0

    # Impute sentinel locations
    has_sentinel = cleaned[col] == sentinel
    if has_sentinel.any():
        cleaned.loc[has_sentinel, col] = int(imputed_value)

    cleaned[col] = cleaned[col].astype(np.int64)
    return cleaned, imputed_value


def clean_avg_ticket(
    df: pd.DataFrame,
    threshold: float = 100.0,
    factor: float = 1000.0,
) -> pd.DataFrame:
    """
    Rectify unit mismatch in avg_ticket_rs.
    Observations in thousand-rupee scale (values < threshold) are converted to rupees.
    """
    cleaned = df.copy()
    col = "avg_ticket_rs"
    if col not in cleaned.columns:
        return cleaned

    # Rows with ticket size < 100 were typed in thousands (e.g. 2.74 instead of 2740)
    thousand_scale_mask = cleaned[col] < threshold
    if thousand_scale_mask.any():
        cleaned.loc[thousand_scale_mask, col] = (
            cleaned.loc[thousand_scale_mask, col] * factor
        ).round()

    cleaned[col] = cleaned[col].astype(np.int64)
    return cleaned


def clean_target_typos(
    df: pd.DataFrame,
    target_col: str = "withdrawal_thousand_rs",
    threshold: float = 1000.0,
    divisor: float = 10.0,
) -> pd.DataFrame:
    """
    Rectify data entry typographical errors where target was entered with an extra trailing zero.
    Withdrawals above threshold (>1000 thousand rs) are divided by divisor (10.0).
    """
    cleaned = df.copy()
    if target_col not in cleaned.columns:
        return cleaned

    excess_mask = cleaned[target_col] > threshold
    if excess_mask.any():
        cleaned.loc[excess_mask, target_col] = (
            cleaned.loc[excess_mask, target_col] / divisor
        ).round(1)

    return cleaned


def clean_data(
    df: pd.DataFrame,
    is_train: bool = True,
    imputed_nearby_shops: Optional[float] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Execute full multi-stage cleaning pipeline on a raw dataframe.
    
    Parameters:
        df: Input raw DataFrame.
        is_train: Whether dataset contains target labels to sanitize.
        imputed_nearby_shops: Pre-computed imputation value (for validation/holdout sets).
        
    Returns:
        Tuple of (cleaned_df, metadata_dict).
    """
    df_clean = df.copy()

    # Step 1: Sentinel value remediation
    df_clean, fill_val = clean_nearby_shops(
        df_clean, sentinel=-999, imputed_value=imputed_nearby_shops
    )

    # Step 2: Unit conversion for ticket size
    df_clean = clean_avg_ticket(df_clean, threshold=100.0, factor=1000.0)

    # Step 3: Target typo correction (only applied to labeled training splits)
    if is_train and "withdrawal_thousand_rs" in df_clean.columns:
        df_clean = clean_target_typos(
            df_clean, target_col="withdrawal_thousand_rs", threshold=1000.0, divisor=10.0
        )

    pipeline_metadata = {
        "imputed_nearby_shops": fill_val,
        "record_count": len(df_clean),
    }

    return df_clean, pipeline_metadata


def build_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str],
) -> ColumnTransformer:
    """
    Construct an end-to-end scikit-learn ColumnTransformer for model consumption.
    Applies StandardScaler to continuous signals and OneHotEncoder to categorical features.
    """
    scaler_step = StandardScaler()
    encoder_step = OneHotEncoder(handle_unknown="ignore", drop="first")

    transformer = ColumnTransformer(
        transformers=[
            ("num_scaler", scaler_step, numeric_features),
            ("cat_encoder", encoder_step, categorical_features),
        ],
        remainder="drop",
    )
    return transformer
