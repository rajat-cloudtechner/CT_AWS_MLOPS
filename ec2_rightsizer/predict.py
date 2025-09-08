import os, pandas as pd, numpy as np, joblib

def _fallback_ebs(features_df: pd.DataFrame) -> pd.Series:
    base = features_df.get("total_ebs_gb", pd.Series([0]*len(features_df))).fillna(0).astype(float)
    ops = features_df.get("disk_total_ops_p95", pd.Series([0]*len(features_df))).fillna(0).astype(float)
    bump = np.where(ops > 5000, 1.5, np.where(ops > 1000, 1.2, 1.0))
    rec = np.maximum(8.0, np.round(base * bump, 0))
    rec = np.where((base==0) & (ops==0), 20.0, rec)
    return pd.Series(rec)

def predict_recommendations(features_df: pd.DataFrame, model_dir: str) -> pd.DataFrame:
    bundle = joblib.load(os.path.join(model_dir, "bundle.joblib"))
    clf = bundle.get("model_cls")
    rgr = bundle.get("model_reg")
    feat_cols = bundle.get("feature_cols", [])

    X = features_df.copy()
    for c in feat_cols:
        if c not in X.columns:
            X[c] = 0
    X = X[feat_cols] if feat_cols else pd.DataFrame(index=X.index)

    out = features_df[["instance_id","instance_type","region"]].copy()

    if clf is not None and not X.empty:
        out["recommended_instance_type"] = clf.predict(X)
    else:
        out["recommended_instance_type"] = features_df["instance_type"].fillna("unknown")

    if rgr is not None and not X.empty:
        out["recommended_ebs_gb"] = np.maximum(8.0, np.round(rgr.predict(X), 0))
    else:
        out["recommended_ebs_gb"] = _fallback_ebs(features_df)

    return out
