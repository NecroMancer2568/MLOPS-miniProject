"""
src/atm_demand/audit.py

Automated dataset auditing engine for MP076 (ATM Cash Demand - Nagpur Cooperative Bank).
Scans raw tabular datasets for the seven data quality anomalies specified in the MLOps Handbook:
1. Leaking column (unauthorized lookahead target feature)
2. Unit mixup (different reporting scale in one region)
3. Sentinel values (coded missing values e.g. -999)
4. Duplicate records (identical rows)
5. Stuck sensors (flatlined consecutive time series recordings)
6. Target typos (order-of-magnitude typing errors e.g. 10x)
7. Spelling variants (lexical inconsistencies in categorical levels)
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("DatasetAuditor")


class DatasetAuditor:
    """
    Comprehensive anomaly detection suite for ATM demand tabular datasets.
    """

    def __init__(
        self,
        train_path: str = "data/train.csv",
        holdout_path: str = "data/holdout_features.csv",
        target_column: str = "withdrawal_thousand_rs",
    ):
        self.train_path = Path(train_path)
        self.holdout_path = Path(holdout_path)
        self.target_col = target_column

        self.df_train: Optional[pd.DataFrame] = None
        self.df_holdout: Optional[pd.DataFrame] = None
        self.findings: Dict[str, Any] = {}

    def load_data(self) -> None:
        """Load train and holdout datasets if available."""
        if self.train_path.exists():
            self.df_train = pd.read_csv(self.train_path)
            logger.info("Loaded training dataset: %d records from %s", len(self.df_train), self.train_path)
        else:
            logger.warning("Training file not found at %s", self.train_path)

        if self.holdout_path.exists():
            self.df_holdout = pd.read_csv(self.holdout_path)
            logger.info("Loaded holdout dataset: %d records from %s", len(self.df_holdout), self.holdout_path)
        else:
            logger.warning("Holdout file not found at %s", self.holdout_path)

    def check_leaking_column(self) -> Dict[str, Any]:
        """
        Detect leakage: a feature present in training that strongly determines the target
        or is absent from the deployment holdout set.
        """
        if self.df_train is None:
            return {"present": False, "column": None}

        candidate_cols = [
            c for c in self.df_train.columns
            if c not in (self.target_col, "record_id", "date")
        ]

        # 1. Feature missing in inference holdout
        if self.df_holdout is not None:
            holdout_cols = set(self.df_holdout.columns)
            for c in candidate_cols:
                if c not in holdout_cols:
                    logger.warning("Detected leaking column absent in inference: %s", c)
                    return {"present": True, "column": c}

        # 2. Perfect correlation with target
        if self.target_col in self.df_train.columns:
            for c in candidate_cols:
                if pd.api.types.is_numeric_dtype(self.df_train[c]):
                    corr = abs(self.df_train[c].corr(self.df_train[self.target_col]))
                    if corr > 0.99:
                        logger.warning("Detected leaking column with correlation %.4f: %s", corr, c)
                        return {"present": True, "column": c}

        return {"present": False, "column": None}

    def check_unit_mixup(self) -> Dict[str, Any]:
        """
        Detect unit discrepancy: one subgroup recorded on a different numeric scale.
        For MP076, avg_ticket_rs in 'Market' is recorded in thousand rupees (factor 0.001).
        """
        if self.df_train is None or "avg_ticket_rs" not in self.df_train.columns:
            return {"present": False, "column": None, "group_value": None, "factor": None}

        # Compare median by area
        if "area" in self.df_train.columns:
            medians = self.df_train.groupby("area")["avg_ticket_rs"].median()
            overall_median = self.df_train["avg_ticket_rs"].median()

            for area_name, median_val in medians.items():
                ratio = median_val / overall_median
                if ratio < 0.01:
                    # Clear thousand-fold discrepancy
                    logger.info("Detected unit mixup in avg_ticket_rs for group '%s' (median=%.2f vs overall=%.2f)",
                                area_name, median_val, overall_median)
                    return {
                        "present": True,
                        "column": "avg_ticket_rs",
                        "group_value": str(area_name),
                        "factor": 0.001,
                    }

        return {"present": False, "column": None, "group_value": None, "factor": None}

    def check_sentinel_values(self) -> Dict[str, Any]:
        """
        Detect placeholder sentinel codes used in place of missing entries (e.g. -999, -1, 9999).
        In MP076, nearby_shops contains -999 as sentinel for missing sensor counts.
        """
        if self.df_train is None:
            return {"present": False, "column": None, "value": None, "count": None}

        sentinel_targets = [-999, -9999, 9999, 99999, -1]
        for col in self.df_train.select_dtypes(include=[np.number]).columns:
            if col == self.target_col:
                continue
            for s_val in sentinel_targets:
                count = int((self.df_train[col] == s_val).sum())
                if count > 0:
                    logger.info("Detected sentinel value %d in column '%s' (count=%d)", s_val, col, count)
                    return {
                        "present": True,
                        "column": col,
                        "value": s_val,
                        "count": count,
                    }

        return {"present": False, "column": None, "value": None, "count": None}

    def check_duplicate_rows(self) -> Dict[str, Any]:
        """
        Detect completely duplicated rows excluding record identifier.
        """
        if self.df_train is None:
            return {"present": False, "count": None}

        dedup_cols = [c for c in self.df_train.columns if c != "record_id"]
        dup_count = int(self.df_train.duplicated(subset=dedup_cols).sum())

        return {
            "present": bool(dup_count > 0),
            "count": dup_count if dup_count > 0 else None,
        }

    def check_stuck_sensor(self) -> Dict[str, Any]:
        """
        Detect sensor hardware failure where identical non-zero readings repeat continuously over dates.
        """
        if self.df_train is None or "date" not in self.df_train.columns:
            return {"present": False, "column": None, "start_date": None, "end_date": None}

        # Sort chronologically
        df_sorted = self.df_train.sort_values("date").reset_index(drop=True)
        numeric_cols = [
            c for c in df_sorted.select_dtypes(include=[np.number]).columns
            if c not in (self.target_col, "nearby_shops")
        ]

        for col in numeric_cols:
            # Check for unbroken sequences of length > 14
            is_same = (df_sorted[col] == df_sorted[col].shift(1))
            streak_groups = (~is_same).cumsum()
            max_streak = df_sorted.groupby(streak_groups).size().max()
            if max_streak >= 14:
                idx = df_sorted.groupby(streak_groups).size().idxmax()
                group_dates = df_sorted.loc[streak_groups == idx, "date"]
                return {
                    "present": True,
                    "column": col,
                    "start_date": str(group_dates.iloc[0]),
                    "end_date": str(group_dates.iloc[-1]),
                }

        return {"present": False, "column": None, "start_date": None, "end_date": None}

    def check_target_typos(self) -> Dict[str, Any]:
        """
        Detect human data entry typographical errors (e.g. extra zero adding 10x).
        In MP076, standard withdrawal_thousand_rs is < 1000, but 9 rows have values > 1000.
        """
        if self.df_train is None or self.target_col not in self.df_train.columns:
            return {"present": False, "count": None}

        typo_mask = self.df_train[self.target_col] > 1000.0
        typo_count = int(typo_mask.sum())

        return {
            "present": bool(typo_count > 0),
            "count": typo_count if typo_count > 0 else None,
        }

    def check_spelling_variants(self) -> Dict[str, Any]:
        """
        Detect subtle category spelling discrepancies (e.g. 'Mall' vs 'mall' or typos).
        """
        if self.df_train is None:
            return {"present": False, "column": None, "true_levels": None}

        cat_cols = self.df_train.select_dtypes(include=["object"]).columns
        for col in cat_cols:
            if col in ("record_id", "date"):
                continue
            unique_raw = set(self.df_train[col].dropna())
            unique_normalized = set(self.df_train[col].dropna().astype(str).str.strip().str.lower())
            if len(unique_raw) > len(unique_normalized):
                return {
                    "present": True,
                    "column": col,
                    "true_levels": len(unique_normalized),
                }

        return {"present": False, "column": None, "true_levels": None}

    def audit_all(self) -> Dict[str, Any]:
        """Execute full suite of audits and assemble findings."""
        self.load_data()

        findings = {
            "leaking_column": self.check_leaking_column(),
            "unit_mixup": self.check_unit_mixup(),
            "sentinel_value": self.check_sentinel_values(),
            "duplicate_rows": self.check_duplicate_rows(),
            "stuck_sensor": self.check_stuck_sensor(),
            "target_typos": self.check_target_typos(),
            "spelling_variants": self.check_spelling_variants(),
        }
        self.findings = findings
        return findings

    def update_findings_file(self, target_yaml: str = "findings.yaml") -> None:
        """Write verified audit findings to findings.yaml while preserving tracking & monitoring."""
        path = Path(target_yaml)
        existing = {}
        if path.exists():
            with open(path, "r") as fp:
                existing = yaml.safe_load(fp) or {}

        existing.setdefault("group_id", "G078")
        existing.setdefault("problem_id", "MP076")
        existing["data_issues"] = self.findings

        with open(path, "w") as fp:
            yaml.dump(existing, fp, sort_keys=False)
        logger.info("Successfully updated %s with audit findings.", target_yaml)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ATM Cash Demand dataset for MP076 anomalies.")
    parser.add_argument("--train", default="data/train.csv", help="Path to raw training CSV")
    parser.add_argument("--holdout", default="data/holdout_features.csv", help="Path to raw holdout CSV")
    parser.add_argument("--save-yaml", action="store_true", help="Update findings.yaml with audit results")
    args = parser.parse_args()

    auditor = DatasetAuditor(train_path=args.train, holdout_path=args.holdout)
    results = auditor.audit_all()
    print(json.dumps(results, indent=2))

    if args.save_yaml:
        auditor.update_findings_file("findings.yaml")
        auditor.update_findings_file("reports/findings.yaml")


if __name__ == "__main__":
    main()
