import os, io, zipfile, requests, pandas as pd, numpy as np, joblib, re, json
from typing import Tuple, Optional, Dict, List
from .utils import shallow_clone, ensure_dir
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report

def _load_from_url(url: str) -> pd.DataFrame:
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    data = r.content
    if url.lower().endswith(".csv"):
        return pd.read_csv(io.BytesIO(data))
    if url.lower().endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(data))
    if url.lower().endswith(".zip"):
        zf = zipfile.ZipFile(io.BytesIO(data))
        names = zf.namelist()
        candidates = [n for n in names if n.lower().endswith((".parquet",".csv"))]
        if not candidates:
            raise FileNotFoundError("ZIP does not contain a CSV/Parquet file")
        name = sorted(candidates)[0]
        with zf.open(name) as f:
            blob = f.read()
        if name.lower().endswith(".parquet"):
            return pd.read_parquet(io.BytesIO(blob))
        else:
            return pd.read_csv(io.BytesIO(blob))
    raise ValueError("Unsupported URL file type. Use .csv, .parquet, or .zip containing one.")

def _load_training_dataset(repo_url: str = None, path_in_repo: str = None, branch: str = "main", dataset_url: str = None) -> pd.DataFrame:
    if dataset_url:
        return _load_from_url(dataset_url)
    if not repo_url or not path_in_repo:
        raise ValueError("Provide either dataset_url OR (repo_url and path_in_repo).")
    repo_dir = shallow_clone(repo_url, branch=branch)
    fpath = os.path.join(repo_dir, path_in_repo)
    if not os.path.exists(fpath):
        raise FileNotFoundError(f"Training dataset not found at {fpath}")
    if fpath.lower().endswith(".parquet"):
        df = pd.read_parquet(fpath)
    else:
        df = pd.read_csv(fpath)
    return df

def _parse_family(inst: Optional[str]) -> str:
    if not isinstance(inst, str):
        return ""
    return inst.split(".",1)[0] if "." in inst else inst

def _build_classifier_features_from_dataset(df: pd.DataFrame) -> pd.DataFrame:
    work = pd.DataFrame()
    if "cpu_usage_pct" in df.columns:
        work["cpu_p95"] = df["cpu_usage_pct"].astype(float).clip(0,100)
    else:
        work["cpu_p95"] = 0.0
    work["vcpu"] = 0.0
    work["memory_gb"] = 0.0
    work["total_ebs_gb"] = 0.0
    work["cpu_per_vcpu"] = 0.0
    work["net_total_p95"] = 0.0
    work["disk_total_ops_p95"] = 0.0
    fam = df["current_instance"].astype(str).map(_parse_family) if "current_instance" in df.columns else pd.Series([""]*len(df))
    top_fam = fam.value_counts().head(15).index
    for f in top_fam:
        work[f"fam_{f}"] = (fam==f).astype(int)
    return work

def _detect_target_columns(df: pd.DataFrame):
    t_inst_col = None
    t_ebs_col = None
    for cand in ["target_instance_type","recommended_instance","recommended_type","target_type"]:
        if cand in df.columns:
            t_inst_col = cand; break
    for cand in ["target_ebs_gb","recommended_ebs_gb","target_total_ebs_gb","ebs_gb"]:
        if cand in df.columns:
            t_ebs_col = cand; break
    return t_inst_col, t_ebs_col

def train_models(out_dir: str, repo_url: str = None, path_in_repo: str = None, branch: str = "main", dataset_url: str = None) -> str:
    ensure_dir(out_dir)
    raw = _load_training_dataset(repo_url=repo_url, path_in_repo=path_in_repo, branch=branch, dataset_url=dataset_url)

    t_inst_col, t_ebs_col = _detect_target_columns(raw)
    if t_inst_col is None and t_ebs_col is None:
        raise ValueError("Dataset must include at least a target column for instance type or EBS size.")

    bundle = {"feature_cols": None, "model_cls": None, "model_reg": None}

    if t_inst_col is not None:
        X_cls = _build_classifier_features_from_dataset(raw)
        y_cls = raw[t_inst_col].astype(str)
        Xtr, Xte, ytr, yte = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42)
        clf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1)
        clf.fit(Xtr, ytr)
        bundle["model_cls"] = clf
        bundle["feature_cols"] = list(X_cls.columns)

    if t_ebs_col is not None:
        X_reg = _build_classifier_features_from_dataset(raw)
        y_reg = raw[t_ebs_col].astype(float)
        Xtr, Xte, ytr, yte = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
        rgr = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        rgr.fit(Xtr, ytr)
        bundle["model_reg"] = rgr
        if bundle["feature_cols"] is None:
            bundle["feature_cols"] = list(X_reg.columns)

    bundle_dir = os.path.join(out_dir, "model_bundle")
    ensure_dir(bundle_dir)
    joblib.dump(bundle, os.path.join(bundle_dir, "bundle.joblib"))
    with open(os.path.join(bundle_dir, "metrics.txt"), "w") as f:
        f.write("Trained components:\\n")
        f.write(f"- classifier: {'yes' if bundle['model_cls'] is not None else 'no'}\\n")
        f.write(f"- regressor : {'yes' if bundle['model_reg'] is not None else 'no'}\\n")
    return bundle_dir
