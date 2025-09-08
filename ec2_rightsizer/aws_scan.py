import boto3, pandas as pd, numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from tqdm import tqdm

def list_regions() -> List[str]:
    ec2 = boto3.client("ec2")
    resp = ec2.describe_regions(AllRegions=True)
    return sorted([r["RegionName"] for r in resp["Regions"] if r.get("OptInStatus") in (None, "opt-in-not-required", "opted-in")])

def describe_instances(region: str) -> List[Dict[str, Any]]:
    ec2 = boto3.client("ec2", region_name=region)
    paginator = ec2.get_paginator("describe_instances")
    out = []
    for page in paginator.paginate():
        for res in page.get("Reservations", []):
            for inst in res.get("Instances", []):
                out.append(inst)
    return out

def describe_instance_types(region: str, types: List[str]) -> Dict[str, Dict[str, Any]]:
    ec2 = boto3.client("ec2", region_name=region)
    out = {}
    for t in set(types):
        try:
            resp = ec2.describe_instance_types(InstanceTypes=[t])
            if resp["InstanceTypes"]:
                it = resp["InstanceTypes"][0]
                out[t] = {
                    "VCpuInfo": it.get("VCpuInfo", {}),
                    "MemoryInfo": it.get("MemoryInfo", {}),
                    "InstanceStorageInfo": it.get("InstanceStorageInfo", {}),
                    "NetworkInfo": it.get("NetworkInfo", {}),
                    "SupportedUsageClasses": it.get("SupportedUsageClasses", []),
                    "SupportedRootDeviceTypes": it.get("SupportedRootDeviceTypes", []),
                }
        except Exception:
            pass
    return out

def list_volumes_by_instance(region: str) -> Dict[str, List[Dict[str, Any]]]:
    ec2 = boto3.client("ec2", region_name=region)
    paginator = ec2.get_paginator("describe_volumes")
    mapping = {}
    for page in paginator.paginate():
        for v in page.get("Volumes", []):
            for att in v.get("Attachments", []):
                iid = att.get("InstanceId")
                if not iid:
                    continue
                mapping.setdefault(iid, []).append({
                    "VolumeId": v["VolumeId"],
                    "Size": v.get("Size"),
                    "Iops": v.get("Iops"),
                    "Throughput": v.get("Throughput"),
                    "VolumeType": v.get("VolumeType"),
                    "State": v.get("State"),
                })
    return mapping

def fetch_cw_metric(cw, namespace, metric, dim_name, dim_val, stat="p95", days=7, period=300):
    end = datetime.utcnow()
    start = end - timedelta(days=days)
    if stat.lower()=="p95":
        stat_cfg = {"ExtendedStatistics": ["p95"]}
    else:
        stat_cfg = {"Statistics": [stat]}
    try:
        resp = cw.get_metric_statistics(
            Namespace=namespace,
            MetricName=metric,
            Dimensions=[{"Name": dim_name, "Value": dim_val}],
            StartTime=start,
            EndTime=end,
            Period=period,
            **stat_cfg
        )
        datapoints = resp.get("Datapoints", [])
        if not datapoints:
            return None
        latest = sorted(datapoints, key=lambda x: x["Timestamp"])[-1]
        if "ExtendedStatistics" in latest and "p95" in latest["ExtendedStatistics"]:
            return latest["ExtendedStatistics"]["p95"]
        for k in ("Average","Maximum","Minimum","Sum"):
            if k in latest:
                return latest[k]
    except Exception:
        return None
    return None

def scan_account(regions: List[str], cloudwatch_days: int = 7) -> pd.DataFrame:
    all_regions = list_regions()
    if "all" in [r.lower() for r in regions]:
        target_regions = all_regions
    else:
        target_regions = regions

    frames = []
    for region in target_regions:
        instances = describe_instances(region)
        if not instances:
            continue
        itypes = [i.get("InstanceType") for i in instances if i.get("InstanceType")]
        itype_info = describe_instance_types(region, itypes)
        vols_map = list_volumes_by_instance(region)
        cw = boto3.client("cloudwatch", region_name=region)

        rows = []
        for inst in tqdm(instances, desc=f"[{region}] instances"):
            iid = inst["InstanceId"]
            itype = inst.get("InstanceType", "")
            state = inst.get("State", {}).get("Name")
            az = inst.get("Placement", {}).get("AvailabilityZone")
            launch = inst.get("LaunchTime")

            meta = itype_info.get(itype, {})
            vcpu = meta.get("VCpuInfo", {}).get("DefaultVCpus")
            mem_mib = meta.get("MemoryInfo", {}).get("SizeInMiB")
            mem_gb = (mem_mib or 0)/1024 if mem_mib else None

            vlist = vols_map.get(iid, [])
            total_ebs_gb = sum([v.get("Size") or 0 for v in vlist]) if vlist else 0

            cpu_p95 = fetch_cw_metric(cw, "AWS/EC2", "CPUUtilization", "InstanceId", iid, stat="p95", days=cloudwatch_days) or 0.0
            netin_p95 = fetch_cw_metric(cw, "AWS/EC2", "NetworkIn", "InstanceId", iid, stat="p95", days=cloudwatch_days) or 0.0
            netout_p95 = fetch_cw_metric(cw, "AWS/EC2", "NetworkOut", "InstanceId", iid, stat="p95", days=cloudwatch_days) or 0.0
            diskreadops_p95 = fetch_cw_metric(cw, "AWS/EC2", "DiskReadOps", "InstanceId", iid, stat="p95", days=cloudwatch_days) or 0.0
            diskwriteops_p95 = fetch_cw_metric(cw, "AWS/EC2", "DiskWriteOps", "InstanceId", iid, stat="p95", days=cloudwatch_days) or 0.0

            rows.append({
                "region": region,
                "instance_id": iid,
                "state": state,
                "availability_zone": az,
                "instance_type": itype,
                "launch_time": launch,
                "vcpu": vcpu,
                "memory_gb": mem_gb,
                "total_ebs_gb": total_ebs_gb,
                "cpu_p95": cpu_p95,
                "netin_p95": netin_p95,
                "netout_p95": netout_p95,
                "diskreadops_p95": diskreadops_p95,
                "diskwriteops_p95": diskwriteops_p95,
            })
        frames.append(pd.DataFrame(rows))

    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return df
