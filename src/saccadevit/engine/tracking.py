"""Optional SwanLab tracking (`log.swanlab`). One run per (experiment, seed, command), grouped by experiment.

Curves (`log`) are for values with a meaningful x-axis (optimizer step, number of looks). One-shot results
(`result`) go into the run config under `result/`, so they appear as columns of the run table instead of
single-point charts, which SwanLab draws as empty panels."""

import subprocess
from pathlib import Path

from omegaconf import OmegaConf


def git_revision() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):  # hw02 copies carry a REVISION file instead of .git
        return Path("REVISION").read_text().strip() if Path("REVISION").is_file() else "unknown"


class Tracker:
    def __init__(self, cfg, job: str):
        self.run = None
        if not cfg.get("log", {}).get("swanlab", False):
            return
        import swanlab

        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        cfg_dict["git_revision"] = git_revision()
        self.run = swanlab.init(project=cfg.log.project, name=f"{cfg.name}/seed{cfg.seed}/{job}", group=cfg.name,
                                job_type=job, tags=[cfg.data.dataset, f"seed{cfg.seed}", job], config=cfg_dict,
                                mode=cfg.log.mode, log_dir=cfg.log.logdir, reinit=True)

    def log(self, metrics: dict, step: int | None = None) -> None:
        if self.run is not None:
            self.run.log({k: float(v) for k, v in metrics.items() if v is not None}, step=step)

    def result(self, metrics: dict) -> None:
        if self.run is not None:
            self.run.config.update({f"result/{k}": float(v) for k, v in metrics.items() if v is not None})

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()
