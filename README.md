# AWS EC2 Rightsizer – v3 (Auto-Scan + Dataset-Compat + Predict)

This version scans your AWS account for EC2 instances, trains from a dataset URL (CSV/Parquet/ZIP),
and **accepts your dataset schema** (e.g., `cpu_usage_pct, mem_usage_pct, current_instance, recommended_instance`).
If EBS targets are missing, it trains only the classifier and computes EBS via heuristic at predict time.

## Quick Start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Full pipeline (edit region as needed)
python -m ec2_rightsizer.cli full-run   --regions us-east-1   --cw-days 7   --dataset-url "https://raw.githubusercontent.com/rajat-cloudtechner/ec2-data-ingestion/main/ec2_dataset.zip"   --out out/
```

## What changed vs v2
- Train accepts datasets with: `cpu_usage_pct`, `mem_usage_pct`, `current_instance`, `recommended_instance`.
- Builds training features compatible with runtime features (cpu_p95 + family one-hots; rest zero-filled).
- If `target_ebs_gb` missing, we skip the regressor and compute `recommended_ebs_gb` with a safe heuristic.

