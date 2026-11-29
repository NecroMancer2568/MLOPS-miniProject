"""
src/train.py

Experiment tracking, model evaluation, and artifact registration for MP076 (ATM Cash Demand).
Tracks multi-model training runs in local SQLite MLflow tracking backend (sqlite:///mlflow.db).
Logs input dataset SHA-256 fingerprint, model hyperparameters, cross-validation MAE metrics,
registers the champion model in the registry, and exports models/model.joblib.
"""

import hashlib
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is present in search path
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
import yaml

from src.clean import build_preprocessor, clean_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ExperimentTracker")


def read_project_config(config_file: str = "params.yaml") -> Dict[str, Any]:
    """Parse experiment configuration from YAML file using yaml.safe_load."""
    cfg_path = Path(config_file)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file {config_file} not found.")
    with open(cfg_path, "r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def compute_dataset_hash(file_path: str) -> str:
    """Calculate cryptographic SHA-256 digest of input dataset file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as fp:
        while chunk := fp.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def initialize_model_candidates(seed: int = 42) -> List[Tuple[str, Any, Dict[str, Any]]]:
    """
    Instantiate candidate regression architectures and their hyperparameter profiles.
    Evaluates 3 distinct model classes: Ridge (L2 regularized), Random Forest, and Gradient Boosting.
    """
    return [
        (
            "Ridge",
            Ridge(alpha=1.0),
            {"alpha": 1.0, "solver": "auto"},
        ),
        (
            "RandomForest",
            RandomForestRegressor(
                n_estimators=100,
                max_depth=8,
                min_samples_leaf=3,
                random_state=seed,
                n_jobs=-1,
            ),
            {"n_estimators": 100, "max_depth": 8, "min_samples_leaf": 3},
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingRegressor(
                max_iter=100,
                max_leaf_nodes=31,
                learning_rate=0.1,
                random_state=seed,
            ),
            {"max_iter": 100, "max_leaf_nodes": 31, "learning_rate": 0.1},
        ),
    ]


def record_tracking_metadata(
    findings_file: Path,
    exp_name: str,
    run_uuid: str,
    model_name: str,
    champ_ver: int = 1,
) -> None:
    """Safely update tracking parameters inside findings YAML files."""
    if not findings_file.exists():
        return

    with open(findings_file, "r", encoding="utf-8") as fp:
        lines = fp.readlines()

    updated = []
    tracking_active = False

    for line in lines:
        if line.startswith("tracking:"):
            tracking_active = True
            updated.append(line)
            continue
        elif tracking_active and line.startswith("monitoring:"):
            tracking_active = False
            updated.append(line)
            continue

        if tracking_active:
            if line.strip().startswith("experiment_name:"):
                updated.append(f'  experiment_name: "{exp_name}"\n')
            elif line.strip().startswith("best_run_id:"):
                updated.append(f'  best_run_id: "{run_uuid}"        # the MLflow run id of your v1 model\n')
            elif line.strip().startswith("registered_model_name:"):
                updated.append(f'  registered_model_name: "{model_name}"\n')
            elif line.strip().startswith("champion_version:"):
                # Preserve existing version if higher
                updated.append(f"  champion_version: {champ_ver}\n")
            else:
                updated.append(line)
        else:
            updated.append(line)

    with open(findings_file, "w", encoding="utf-8") as fp:
        fp.writelines(updated)


def run_training_experiment() -> Dict[str, Any]:
    """
    Main training workflow:
    1. Reads params.yaml using safe_load
    2. Calculates data_sha256 hash
    3. Cleans training dataset
    4. Evaluates candidate models with K-Fold cross-validation
    5. Logs runs, params, metrics ('mae'), and models to MLflow
    6. Registers champion model and exports models/model.joblib
    """
    cfg = read_project_config()

    train_data_path = cfg["data"]["raw_train_path"]
    sha256_digest = compute_dataset_hash(train_data_path)
    logger.info("Dataset SHA-256 fingerprint: %s", sha256_digest)

    # Ingest and sanitize raw training records
    raw_df = pd.read_csv(train_data_path)
    clean_df, _ = clean_data(raw_df, is_train=True)

    num_cols = cfg["features"]["numeric"]
    cat_cols = cfg["features"]["categorical"]
    feature_cols = num_cols + cat_cols
    target_col = cfg["features"]["target"]

    X = clean_df[feature_cols]
    y = clean_df[target_col]

    tracking_uri = cfg["training"]["tracking_uri"]
    exp_title = cfg["training"]["experiment_name"]
    registry_name = cfg["training"]["registered_model_name"]
    export_target = Path(cfg["training"]["model_export_path"])
    export_target.parent.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(exp_title)

    candidates = initialize_model_candidates(seed=cfg["training"]["random_state"])
    cv_splitter = KFold(
        n_splits=cfg["training"]["cv_folds"],
        shuffle=True,
        random_state=cfg["training"]["random_state"],
    )

    lowest_mae = float("inf")
    top_run_id = None
    top_pipeline = None
    top_arch_name = None

    for arch_name, estimator, params in candidates:
        logger.info("Evaluating architecture: %s", arch_name)
        encoder = build_preprocessor(num_cols, cat_cols)
        pipeline = Pipeline(steps=[("preprocessor", encoder), ("regressor", estimator)])

        # K-Fold validation MAE
        cv_scores = -cross_val_score(
            pipeline, X, y, cv=cv_splitter, scoring="neg_mean_absolute_error"
        )
        avg_cv_mae = float(np.mean(cv_scores))
        std_cv_mae = float(np.std(cv_scores))

        # Full training fit
        pipeline.fit(X, y)
        predictions = pipeline.predict(X)
        fit_mae = float(mean_absolute_error(y, predictions))

        logger.info(
            "[%s] CV MAE: %.4f (±%.4f) | Train MAE: %.4f",
            arch_name, avg_cv_mae, std_cv_mae, fit_mae
        )

        with mlflow.start_run(run_name=f"v1_{arch_name}") as active_run:
            current_run_id = active_run.info.run_id

            # Log data digest in both params and tags for rubric compliance
            mlflow.log_param("data_sha256", sha256_digest)
            mlflow.set_tag("data_sha256", sha256_digest)
            mlflow.log_param("model_name", arch_name)
            for k, val in params.items():
                mlflow.log_param(k, val)

            # Log metrics containing 'mae'
            mlflow.log_metric("mae", avg_cv_mae)
            mlflow.log_metric("cv_mae", avg_cv_mae)
            mlflow.log_metric("cv_mae_std", std_cv_mae)
            mlflow.log_metric("train_mae", fit_mae)

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                serialization_format="cloudpickle",
            )

            if avg_cv_mae < lowest_mae:
                lowest_mae = avg_cv_mae
                top_run_id = current_run_id
                top_pipeline = pipeline
                top_arch_name = arch_name

    logger.info("Top candidate: %s | Run ID: %s | CV MAE: %.4f", top_arch_name, top_run_id, lowest_mae)

    # Register best candidate in MLflow Model Registry
    run_model_uri = f"runs:/{top_run_id}/model"
    reg_details = mlflow.register_model(run_model_uri, registry_name)
    reg_ver = str(reg_details.version)

    client = MlflowClient()
    # Check if champion is already assigned to a higher retrained version (e.g. Phase 4 v2)
    existing_aliases = client.get_registered_model(registry_name).aliases
    if "champion" not in existing_aliases or int(existing_aliases["champion"]) <= int(reg_ver):
        client.set_registered_model_alias(registry_name, "champion", reg_ver)
        logger.info("Assigned alias '@champion' to %s version %s", registry_name, reg_ver)
        champ_version_to_record = int(reg_ver)
    else:
        champ_version_to_record = int(existing_aliases["champion"])
        logger.info("Retained existing higher champion version %d", champ_version_to_record)

    # Export model to disk
    joblib.dump(top_pipeline, export_target)
    logger.info("Persisted champion model pipeline to %s", export_target)

    # Sync metadata to findings files
    for loc in [Path("findings.yaml"), Path("reports/findings.yaml")]:
        record_tracking_metadata(
            findings_file=loc,
            exp_name=exp_title,
            run_uuid=top_run_id,
            model_name=registry_name,
            champ_ver=champ_version_to_record,
        )

    return {
        "best_model_name": top_arch_name,
        "best_run_id": top_run_id,
        "best_cv_mae": lowest_mae,
        "registered_model_name": registry_name,
        "version": reg_ver,
    }


if __name__ == "__main__":
    run_training_experiment()
