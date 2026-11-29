# Group G078

Problem: **MP076** --- ATM Cash Demand (Nagpur)

Faculty: Dhananjay Kumar | Batch: 77

## Members
- **S24CSEU0220** - Manas Tewari
- **S24CSEU0113** - Utsav.
- **S24CSEU0290** - Rishika Rastogi
- **S24CSEU0278** - Mehedi Hasan
- **S24CSEU0268** - Mayank Kumar

---

## Project Overview
Nagpur Cooperative Bank ATM cash withdrawal prediction service (`withdrawal_thousand_rs`).
This repository contains the complete production-grade MLOps pipeline:
- **Data Engineering**: Data cleaning, sentinel handling, unit conversion, and target anomaly fixes.
- **DVC Versioning**: Tracking dataset versions.
- **Experiment Tracking**: SQLite MLflow tracking (`sqlite:///mlflow.db`) with model registry and `@champion` aliasing.
- **Serving**: FastAPI service implementing client input validation rules and structured stdout JSON logging.
- **CI/CD**: GitHub Actions workflow testing code via pytest.
- **Deployment**: Docker containerization (`mp076-api:1.0`) and Kubernetes orchestration manifests (`mp076-api`, `mp076-svc`).
- **Monitoring & Retraining**: 10-bin Population Stability Index (PSI) drift monitoring, group fairness audit, and chronological retraining.
