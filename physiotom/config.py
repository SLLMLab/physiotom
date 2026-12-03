"""Paths and settings.

Everything is read from one YAML file (default: ``configs/paths.yaml``, see ``configs/paths.example.yaml``)::

    work_dir: ./work          # every derived file goes here (4-Hz signals, frames, built items, model outputs)
    workers: 4                # CPU processes for signal processing
    datasets: {case: ..., mahnob: ..., amigos: ..., deap: ..., popane: ..., wesad: ..., ceap: ..., avdos: ...}
    videos:   {case: ..., ceap: ..., avdos: ...}

Only the datasets you list are built; the tasks that need a missing dataset skip its items and say so.
The work directory holds data derived from licensed datasets: never redistribute it.
"""
import os
from pathlib import Path

import yaml

DATASETS = ["case", "mahnob", "amigos", "deap", "popane", "wesad", "ceap", "avdos"]


class Config:
    def __init__(self, path=None):
        path = Path(path or os.environ.get("PHYSIOTOM_CONFIG", "configs/paths.yaml"))
        if not path.exists():
            raise SystemExit(f"config file {path} not found: copy configs/paths.example.yaml to {path} and edit it")
        c = yaml.safe_load(path.read_text()) or {}
        base = path.resolve().parent.parent if path.resolve().parent.name == "configs" else path.resolve().parent
        self.work = Path(os.path.expanduser(str(c.get("work_dir", "work"))))
        if not self.work.is_absolute():
            self.work = base / self.work
        self.workers = int(c.get("workers") or os.cpu_count() or 1)
        self.ds = {k: Path(os.path.expanduser(str(v))) for k, v in (c.get("datasets") or {}).items() if v}
        self.videos = {k: Path(os.path.expanduser(str(v))) for k, v in (c.get("videos") or {}).items() if v}
        self.repo = Path(__file__).resolve().parent.parent
        for d in ("series", "frames", "built", "runs", "scores", "cot"):
            (self.work / d).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ locations
    def raw(self, ds):
        if ds not in self.ds:
            raise KeyError(f"dataset '{ds}' is not configured (datasets.{ds} in the config file)")
        return self.ds[ds]

    def has(self, ds):
        return ds in self.ds and self.ds[ds].exists()

    @property
    def series(self):
        return self.work / "series"

    @property
    def frames(self):
        return self.work / "frames"

    @property
    def built(self):
        return self.work / "built"

    @property
    def runs(self):
        return self.work / "runs"

    @property
    def manifests(self):
        return self.repo / "manifests"
