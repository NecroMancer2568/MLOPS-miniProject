"""
src/monitor.py

Monitoring, drift detection (PSI), group fairness audit, model retraining (v2),
promotion decision, and holdout prediction generation for MP076.

Operations:
1. Compute 10-bin PSI for all numeric features between cleaned train.csv and later.csv.
2. Compute v1's MAE per area on later.csv to identify worst-served group.
3. Chronologically sort later.csv and split 70/30 (retrain/check).
4. Train v2 on cleaned train.csv + first 70% of later.csv.
5. Compare v1 and v2 on the last 30% check split.
6. Apply client 15% promotion rule and register champion in MLflow.
7. Generate predictions/holdout_predictions.csv.
8. Update monitoring section in findings.yaml.
"""

import hashlib
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
import yaml

from src.clean import build_preprocessor, clean_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("MonitoringPipeline")


def compute_psi(
    expected: np.ndarray, actual: np.ndarray, num_bins: int = 10, epsilon: float = 1e-4
) -> float:
    """
    Calculate 10-bin Population Stability Index (PSI) using decile breakpoints of expected data.
    """
    breakpoints = np.percentile(expected, np.linspace(0, 100, num_bins + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=breakpoints)
    act_counts, _ = np.histogram(actual, bins=breakpoints)

    exp_pct = exp_counts / len(expected)
    act_pct = act_counts / len(actual)

    # Handle zero frequencies with epsilon smoothing
    exp_pct = np.where(exp_pct == 0, epsilon, exp_pct)
    act_pct = np.where(act_pct == 0, epsilon, act_pct)

    # Normalize to 1.0
    exp_pct = exp_pct / np.sum(exp_pct)
    act_pct = act_pct / np.sum(act_pct)

    psi_val = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(np.round(psi_val, 4))


def run_monitoring_and_retraining(
    train_path: str = "data/train.csv",
    later_path: str = "data/later.csv",
    holdout_path: str = "data/holdout_features.csv",
    config_path: str = "params.yaml",
) -> Dict[str, Any]:
    """Execute Stage 4 end-to-end monitoring, retraining, and prediction pipeline."""
    with open(config_path, "r") as fp:
        config = yaml.safe_load(fp)

    features = config["features"]["numeric"] + config["features"]["categorical"]
    numeric_features = config["features"]["numeric"]
    categorical_features = config["features"]["categorical"]
    target_col = config["features"]["target"]

    # 1. Load and clean datasets
    df_train_raw = pd.read_csv(train_path)
    df_train_clean, _ = clean_data(df_train_raw, is_train=True)

    df_later = pd.read_csv(later_path)
    df_holdout = pd.read_csv(holdout_path)

    # 2. Compute 10-bin PSI for all numeric columns
    logger.info("Computing 10-bin Population Stability Index (PSI)...")
    psi_results = {}
    for col in numeric_features:
        psi_results[col] = compute_psi(
            expected=df_train_clean[col].values,
            actual=df_later[col].values,
            num_bins=10,
        )
        logger.info(f"  PSI({col}): {psi_results[col]}")

    most_drifted = max(psi_results, key=psi_results.get)
    logger.info(f"Most drifted feature: {most_drifted} (PSI={psi_results[most_drifted]})")

    # 3. Compute v1's MAE on later.csv by area
    logger.info("Evaluating v1 MAE on later.csv by area...")
    model_v1 = joblib.load(config["training"]["model_export_path"])
    later_preds_v1 = model_v1.predict(df_later[features])

    mae_by_group = {}
    for area_val, grp in df_later.groupby("area"):
        grp_preds = model_v1.predict(grp[features])
        grp_mae = float(np.round(mean_absolute_error(grp[target_col], grp_preds), 4))
        mae_by_group[area_val] = grp_mae
        logger.info(f"  Area '{area_val}' (n={len(grp)}): MAE = {grp_mae}")

    worst_served = max(mae_by_group, key=mae_by_group.get)
    logger.info(f"Worst served group: {worst_served} (MAE={mae_by_group[worst_served]})")

    # 4. Chronological 70/30 split on later.csv
    logger.info("Splitting later.csv chronologically by date (70% retrain, 30% check)...")
    later_sorted = df_later.sort_values("date").reset_index(drop=True)
    split_idx = int(len(later_sorted) * 0.7)

    later_train = later_sorted.iloc[:split_idx].copy()
    later_check = later_sorted.iloc[split_idx:].copy()

    # 5. Evaluate v1 on check split
    v1_check_preds = model_v1.predict(later_check[features])
    mae_v1_on_check = float(np.round(mean_absolute_error(later_check[target_col], v1_check_preds), 4))
    logger.info(f"MAE v1 on check set (last 30%): {mae_v1_on_check}")

    # 6. Train v2 on combined dataset: cleaned train.csv + first 70% of later.csv
    logger.info("Training model v2 on cleaned train.csv + first 70% of later.csv...")
    combined_train = pd.concat(
        [df_train_clean[features + [target_col]], later_train[features + [target_col]]],
        ignore_index=True,
    )
    X_comb = combined_train[features]
    y_comb = combined_train[target_col]

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    regressor_v2 = HistGradientBoostingRegressor(
        max_iter=100, max_leaf_nodes=31, learning_rate=0.1, random_state=config["training"]["random_state"]
    )
    pipeline_v2 = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor_v2)])
    pipeline_v2.fit(X_comb, y_comb)

    # 7. Evaluate v2 on check split
    v2_check_preds = pipeline_v2.predict(later_check[features])
    mae_v2_on_check = float(np.round(mean_absolute_error(later_check[target_col], v2_check_preds), 4))
    logger.info(f"MAE v2 on check set (last 30%): {mae_v2_on_check}")

    # 8. Client promotion rule: promote if MAE is >= 15% lower than v1
    improvement = (mae_v1_on_check - mae_v2_on_check) / mae_v1_on_check
    logger.info(f"Relative improvement: {improvement * 100:.2f}% (Threshold: 15.0%)")

    decision = "promote" if improvement >= 0.15 else "keep"
    logger.info(f"Promotion decision: '{decision}'")

    # 9. MLflow tracking & Champion Model Registry
    tracking_uri = config["training"]["tracking_uri"]
    experiment_name = config["training"]["experiment_name"]
    registered_model_name = config["training"]["registered_model_name"]
    model_export_path = Path(config["training"]["model_export_path"])

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with open(train_path, "rb") as fp:
        data_sha256 = hashlib.sha256(fp.read()).hexdigest()

    with mlflow.start_run(run_name="v2_retrained") as run:
        v2_run_id = run.info.run_id
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_name", "v2_HistGradientBoosting")
        mlflow.log_param("train_records", len(combined_train))
        mlflow.log_param("decision", decision)
        mlflow.log_metric("mae", mae_v2_on_check)
        mlflow.log_metric("mae_v2_on_check", mae_v2_on_check)
        mlflow.log_metric("mae_v1_on_check", mae_v1_on_check)
        mlflow.log_metric("improvement_pct", float(np.round(improvement * 100, 2)))

        mlflow.sklearn.log_model(
            sk_model=pipeline_v2,
            artifact_path="model",
            serialization_format="cloudpickle",
        )

    client = MlflowClient()
    model_uri = f"runs:/{v2_run_id}/model"
    reg_v2 = mlflow.register_model(model_uri, registered_model_name)
    v2_version = str(reg_v2.version)

    champion_version = 1
    if decision == "promote":
        champion_version = int(v2_version)
        client.set_registered_model_alias(registered_model_name, "champion", v2_version)
        # Also alias v1_ridge registry entry if present
        try:
            client.set_registered_model_alias("v1_ridge", "champion", v2_version)
        except Exception:
            pass
        joblib.dump(pipeline_v2, model_export_path)
        champion_model = pipeline_v2
        logger.info(f"Promoted v2 (version {v2_version}) to @champion and exported to {model_export_path}")
    else:
        champion_model = model_v1
        logger.info("Keeping v1 as @champion")

    # 10. Generate predictions for data/holdout_features.csv
    logger.info("Generating final holdout predictions...")
    holdout_preds_raw = champion_model.predict(df_holdout[features])
    # Cash withdrawals are non-negative
    holdout_preds_clean = np.clip(holdout_preds_raw, 0.0, None)

    pred_df = pd.DataFrame(
        {
            "record_id": df_holdout["record_id"],
            "prediction": np.round(holdout_preds_clean, 4),
        }
    )

    pred_dir = Path("predictions")
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_path = pred_dir / "holdout_predictions.csv"
    pred_df.to_csv(pred_path, index=False)
    logger.info(f"Saved {len(pred_df)} predictions to {pred_path}")

    # 11. Update findings.yaml in both root and reports/
    monitoring_data = {
        "psi": psi_results,
        "most_drifted_feature": most_drifted,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served,
        "mae_v1_on_check": mae_v1_on_check,
        "mae_v2_on_check": mae_v2_on_check,
        "decision": decision,
    }

    for fpath in [Path("findings.yaml"), Path("reports/findings.yaml")]:
        if fpath.exists():
            update_findings_monitoring(
                findings_file=fpath,
                monitoring_data=monitoring_data,
                champion_version=champion_version,
            )
            logger.info(f"Updated monitoring section in {fpath}")

    return {
        "psi": psi_results,
        "most_drifted_feature": most_drifted,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served,
        "mae_v1_on_check": mae_v1_on_check,
        "mae_v2_on_check": mae_v2_on_check,
        "decision": decision,
        "champion_version": champion_version,
    }


def update_findings_monitoring(
    findings_file: Path,
    monitoring_data: Dict[str, Any],
    champion_version: int,
) -> None:
    """Update findings.yaml while preserving comments and formatting."""
    with open(findings_file, "r") as fp:
        lines = fp.read().splitlines()

    new_lines = []
    in_monitoring = False
    in_psi = False
    in_mae_group = False

    for line in lines:
        if line.strip().startswith("champion_version:"):
            new_lines.append(f"  champion_version: {champion_version}")
            continue

        if line.startswith("monitoring:"):
            in_monitoring = True
            new_lines.append(line)
            continue

        if not in_monitoring:
            new_lines.append(line)
            continue

        # Inside monitoring block
        if line.strip().startswith("psi:"):
            in_psi = True
            in_mae_group = False
            new_lines.append(line)
            continue

        if in_psi:
            if any(line.strip().startswith(k + ":") for k in monitoring_data["psi"]):
                key = line.strip().split(":")[0]
                new_lines.append(f"    {key}: {monitoring_data['psi'][key]}")
                continue
            else:
                in_psi = False

        if line.strip().startswith("most_drifted_feature:"):
            new_lines.append(f"  most_drifted_feature: {monitoring_data['most_drifted_feature']}")
            continue

        if line.strip().startswith("mae_by_group:"):
            in_mae_group = True
            new_lines.append(line)
            continue

        if in_mae_group:
            stripped = line.strip()
            matched = False
            for group_k in ["Market", "Residential", "Highway"]:
                if stripped.startswith(f"'{group_k}':") or stripped.startswith(f"{group_k}:"):
                    val = monitoring_data["mae_by_group"].get(group_k, 0.0)
                    new_lines.append(f"    '{group_k}': {val}")
                    matched = True
                    break
            if matched:
                continue
            else:
                in_mae_group = False

        if line.strip().startswith("worst_served_group:"):
            new_lines.append(f"  worst_served_group: {monitoring_data['worst_served_group']}")
            continue

        if line.strip().startswith("mae_v1_on_check:"):
            new_lines.append(f"  mae_v1_on_check: {monitoring_data['mae_v1_on_check']}    # v1 on the last 30% of later.csv (by date)")
            continue

        if line.strip().startswith("mae_v2_on_check:"):
            new_lines.append(f"  mae_v2_on_check: {monitoring_data['mae_v2_on_check']}    # v2 on the same rows")
            continue

        if line.strip().startswith("decision:"):
            new_lines.append(f"  decision: {monitoring_data['decision']}           # promote or keep")
            continue

        new_lines.append(line)

    with open(findings_file, "w") as fp:
        fp.write("\n".join(new_lines) + "\n")


if __name__ == "__main__":
    run_monitoring_and_retraining()
