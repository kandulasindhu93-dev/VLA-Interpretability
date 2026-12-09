"""Manifest-backed real dataset loader shared by nuScenes, Talk2Car and BDD100K.

Each JSONL row contains frames (ordered image paths), instruction (optional),
and action (optional dict with steering, brake, lane_change). Paths are relative
to the dataset root. Missing action labels remain missing; they are never guessed.
"""
import json
from pathlib import Path
from typing import Any, Dict

import torch
from PIL import Image

from .base_dataset import DrivingDataset, DatasetUnavailableError
from .transforms import image_to_tensor


class ManifestDrivingDataset(DrivingDataset):
    manifest_name = "sequences.jsonl"

    def __init__(self, root: str, manifest: str = None, sequence_length: int = 9, image_size: int = 32, **kwargs):
        super().__init__(root)
        root_path = self.require_root()
        self.sequence_length = sequence_length
        self.image_size = image_size
        manifest_path = root_path / (manifest or self.manifest_name)
        if not manifest_path.is_file():
            raise DatasetUnavailableError(f"Missing manifest: {manifest_path}")
        self.rows = []
        with manifest_path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row.get("frames"), list) or not row["frames"]:
                    raise ValueError(f"{manifest_path}:{line_no}: 'frames' must be a non-empty list")
                self.rows.append(row)
        if not self.rows:
            raise ValueError(f"Manifest has no samples: {manifest_path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.rows[index]
        paths = [self.root / p for p in row["frames"]]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing frame(s): {', '.join(missing[:3])}")
        # Evenly sample long clips; repeat the first image for short clips.
        if len(paths) >= self.sequence_length:
            ids = torch.linspace(0, len(paths) - 1, self.sequence_length).round().long().tolist()
            paths = [paths[i] for i in ids]
        else:
            paths = [paths[0]] * (self.sequence_length - len(paths)) + paths
        frames = torch.stack([image_to_tensor(Image.open(p), size=self.image_size) for p in paths])
        return {
            "frames": frames,
            "instruction": row.get("instruction", ""),
            "action": row.get("action", {}),
            "metadata": {"dataset": self.dataset_name, "id": row.get("id", str(index)), **row.get("metadata", {})},
        }
