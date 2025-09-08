import argparse, os, pandas as pd
from .utils import ensure_dir
from .aws_scan import scan_account
from .features import build_features
from .train import train_models
from .predict import predict_recommendations

def cmd_scan(args):
    regions = args.regions if args.regions else ["all"]
    cw_days = int(args.cw_days or 7)
    out_dir = args.out or "out"
    ensure_dir(out_dir)

    scan_df = scan_account(regions, cloudwatch_days=cw_days)
    if scan_df.empty:
        print("No instances found or scan returned empty.")
        return 1
    scan_path = os.path.join(out_dir, "scan_raw.parquet")
    scan_df.to_parquet(scan_path, index=False)

    feat_df = build_features(scan_df)
    feat_path = os.path.join(out_dir, "scan_features.parquet")
    feat_df.to_parquet(feat_path, index=False)

    print(f"Wrote:\n - {scan_path}\n - {feat_path}")
    return 0

def cmd_train(args):
    out_dir = args.out or "out"
    ensure_dir(out_dir)

    dataset_url = args.dataset_url
    repo = args.github_dataset
    path = args.github_path
    branch = args.github_branch or "main"

    if not dataset_url and not (repo and path):
        print("ERROR: provide --dataset-url OR (--github-dataset and --github-path)")
        return 2

    bundle_dir = train_models(
        out_dir=out_dir,
        repo_url=repo,
        path_in_repo=path,
        branch=branch,
        dataset_url=dataset_url,
    )
    print(f"Model bundle saved to: {bundle_dir}")
    return 0

def cmd_predict(args):
    feat_path = args.inp or "out/scan_features.parquet"
    model_dir = args.model or "out/model_bundle"
    out_dir = args.out or "out"
    ensure_dir(out_dir)

    feat_df = pd.read_parquet(feat_path)
    preds = predict_recommendations(feat_df, model_dir)
    preds_csv = os.path.join(out_dir, "recommendations.csv")
    preds_parq = os.path.join(out_dir, "recommendations.parquet")
    preds.to_csv(preds_csv, index=False)
    preds.to_parquet(preds_parq, index=False)
    print(f"Wrote:\n - {preds_csv}\n - {preds_parq}")
    return 0

def cmd_full_run(args):
    s = cmd_scan(args)
    if s != 0:
        return s
    s = cmd_train(args)
    if s != 0:
        return s
    setattr(args, "inp", os.path.join(args.out or "out", "scan_features.parquet"))
    setattr(args, "model", os.path.join(args.out or "out", "model_bundle"))
    s = cmd_predict(args)
    return s

def main():
    p = argparse.ArgumentParser(description="EC2 Rightsizer – scan, train (from dataset URL), predict.")
    sub = p.add_subparsers(dest="cmd")

    ps = sub.add_parser("scan", help="Scan AWS and build feature table")
    ps.add_argument("--regions", nargs="+", default=["all"], help="One or more regions, or 'all'")
    ps.add_argument("--cw-days", dest="cw_days", default=7, help="CloudWatch lookback days")
    ps.add_argument("--out", default="out", help="Output directory")
    ps.set_defaults(func=cmd_scan)

    pt = sub.add_parser("train", help="Train model from dataset URL or GitHub repo")
    pt.add_argument("--dataset-url", help="Direct URL to CSV/Parquet or ZIP containing it")
    pt.add_argument("--github-dataset", help="GitHub repo URL (https or ssh)")
    pt.add_argument("--github-path", help="Path to CSV/Parquet inside repo")
    pt.add_argument("--github-branch", default="main")
    pt.add_argument("--out", default="out")
    pt.set_defaults(func=cmd_train)

    pp = sub.add_parser("predict", help="Predict recommendations for scanned instances")
    pp.add_argument("--in", dest="inp", default="out/scan_features.parquet")
    pp.add_argument("--model", default="out/model_bundle")
    pp.add_argument("--out", default="out")
    pp.set_defaults(func=cmd_predict)

    pf = sub.add_parser("full-run", help="Scan + Train + Predict in one go")
    pf.add_argument("--regions", nargs="+", default=["all"])
    pf.add_argument("--cw-days", dest="cw_days", default=7)
    pf.add_argument("--dataset-url", help="Direct URL to CSV/Parquet or ZIP containing it")
    pf.add_argument("--github-dataset", help="GitHub repo URL (https or ssh)")
    pf.add_argument("--github-path", help="Path to CSV/Parquet inside repo")
    pf.add_argument("--github-branch", default="main")
    pf.add_argument("--out", default="out")
    pf.set_defaults(func=cmd_full_run)

    args = p.parse_args()
    if not hasattr(args, "func"):
        p.print_help()
        return 1
    return args.func(args)

if __name__ == "__main__":
    raise SystemExit(main())
