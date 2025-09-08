from pydantic import BaseModel
from typing import List, Optional

class Settings(BaseModel):
    regions: List[str] = ["all"]
    cloudwatch_days: int = 14
    output_dir: str = "out"

    github_repo: Optional[str] = None
    github_path: Optional[str] = None
    github_branch: str = "main"
    dataset_url: Optional[str] = None
