import pandas as pd, numpy as np

def build_features(scan_df: pd.DataFrame) -> pd.DataFrame:
    df = scan_df.copy()
    df["vcpu"] = df["vcpu"].fillna(0)
    df["memory_gb"] = df["memory_gb"].fillna(0)
    df["total_ebs_gb"] = df["total_ebs_gb"].fillna(0)

    df["family"] = df["instance_type"].fillna("").apply(lambda s: s.split(".")[0] if "." in s else s)

    df["cpu_per_vcpu"] = np.where(df["vcpu"]>0, df["cpu_p95"]/df["vcpu"], 0.0)
    df["net_total_p95"] = df["netin_p95"] + df["netout_p95"]
    df["disk_total_ops_p95"] = df["diskreadops_p95"] + df["diskwriteops_p95"]

    feat = df[[
        "vcpu","memory_gb","total_ebs_gb","cpu_p95","cpu_per_vcpu","net_total_p95","disk_total_ops_p95"
    ]].copy()

    top_fam = df["family"].value_counts().head(15).index
    for f in top_fam:
        feat[f"fam_{f}"] = (df["family"]==f).astype(int)

    feat["instance_id"] = df["instance_id"]
    feat["instance_type"] = df["instance_type"]
    feat["region"] = df["region"]
    return feat
