import os, subprocess, tempfile, shutil, datetime
from pathlib import Path

def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)

def run(cmd, cwd=None):
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = p.communicate()
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDOUT:\n{out}\nSTDERR:\n{err}")
    return out

def shallow_clone(repo_url: str, branch: str = "main") -> str:
    tmp = tempfile.mkdtemp(prefix="repo_")
    run(["git", "init"], cwd=tmp)
    run(["git", "remote", "add", "origin", repo_url], cwd=tmp)
    run(["git", "fetch", "--depth", "1", "origin", branch], cwd=tmp)
    run(["git", "checkout", "-b", branch, f"origin/{branch}"], cwd=tmp)
    return tmp

def human_ts():
    return datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
