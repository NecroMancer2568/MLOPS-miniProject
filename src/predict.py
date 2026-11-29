"""
src/predict.py

Inference and holdout prediction generation module for MP076 (ATM Cash Demand - Nagpur).
Loads the champion regression pipeline from models/model.joblib, ingests unlabelled
holdout features (data/holdout_features.csv), performs input sanitation, and writes
the final submission CSV to predictions/holdout_predictions.csv.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

# Ensure project root is present in search path
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import joblib
import numpy as np
import pandas as pd
import yaml

from src.clean import clean_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("HoldoutPredictor")


def generate_holdout_predictions(
    model_path: str = "models/model.joblib",
    features_path: str = "data/holdout_features.csv",
    output_path: str = "predictions/holdout_predictions.csv",
    config_path: str = "params.yaml",
) -> pd.DataFrame:
    """
    Generate batch predictions on holdout features using champion model artifact.
    
    Parameters:
        model_path: Path to serialized champion model pipeline (.joblib).
        features_path: Path to unlabelled holdout CSV features.
        output_path: Target path for predictions CSV.
        config_path: Path to params.yaml.
        
    Returns:
        DataFrame containing columns: ['record_id', 'prediction']
    """
    model_file = Path(model_path)
    feat_file = Path(features_path)
    out_file = Path(output_path)

    if not model_file.exists():
        raise FileNotFoundError(f"Champion model not found at {model_path}. Train model first.")
    if not feat_file.exists():
        raise FileNotFoundError(f"Holdout features file not found at {features_path}.")

    logger.info("Loading champion model pipeline from %s", model_file)
    pipeline = joblib.load(model_file)

    logger.info("Reading holdout features from %s", feat_file)
    df_raw = pd.read_csv(feat_file)
    total_records = len(df_raw)
    logger.info("Total holdout records ingested: %d", total_records)

    # Clean holdout features using fitted preprocessing rules
    df_clean, _ = clean_data(df_raw, is_train=False)

    # Extract required input feature subset from params.yaml if available
    features_subset = None
    if Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as fp:
            cfg = yaml.safe_load(fp)
            num_cols = cfg.get("features", {}).get("numeric", [])
            cat_cols = cfg.get("features", {}).get("categorical", [])
            features_subset = num_cols + cat_cols

    if features_subset:
        X_infer = df_clean[features_subset]
    else:
        # Fallback to standard 8 features
        default_features = [
            "nearby_shops", "days_to_salary", "footfall_index",
            "distance_to_market_km", "avg_ticket_rs", "other_atms_1km",
            "atm_type", "area"
        ]
        X_infer = df_clean[default_features]

    # Generate point predictions
    raw_preds = pipeline.predict(X_infer)
    clean_preds = np.round(np.clip(raw_preds, a_min=1.0, a_max=None), 2)

    # Format submission DataFrame
    df_submission = pd.DataFrame({
        "record_id": df_raw["record_id"],
        "prediction": clean_preds,
    })

    # Validate output schema and row counts
    assert len(df_submission) == total_records, f"Row count mismatch: {len(df_submission)} vs {total_records}"
    assert not df_submission["prediction"].isna().any(), "Predictions contain NaN values."
    assert list(df_submission.columns) == ["record_id", "prediction"], "Columns must be exactly record_id,prediction"

    # Persist predictions to target destination
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df_submission.to_csv(out_file, index=False)
    logger.info("Successfully exported %d holdout predictions to %s", len(df_submission), out_file)

    return df_submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ATM demand holdout predictions for MP076.")
    parser.add_argument("--model", default="models/model.joblib", help="Path to champion joblib model")
    parser.add_argument("--features", default="data/holdout_features.csv", help="Path to holdout CSV")
    parser.add_argument("--output", default="predictions/holdout_predictions.csv", help="Path to output CSV")
    parser.add_argument("--config", default="params.yaml", help="Path to params.yaml")
    args = parser.parse_args()

    generate_holdout_predictions(
        model_path=args.model,
        features_path=args.features,
        output_path=args.output,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
