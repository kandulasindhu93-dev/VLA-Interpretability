"""Common, honest dataset contract for driving VLA experiments."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
import torch

class DatasetUnavailableError(FileNotFoundError):
    """Raised when a configured external dataset is absent or incomplete."""

@dataclass(frozen=True)
class ActionMapping:
    """Describes labels actually available after dataset-specific preprocessing."""
    steering: Optional[str] = None
    brake: Optional[str] = None
    lane_change: Optional[str] = None
    notes: str = "No action labels are inferred by this adapter."

class DrivingDataset(torch.utils.data.Dataset, ABC):
    """Every sample has frames, language, action dictionary, and metadata."""
    dataset_name = "unknown"
    action_mapping = ActionMapping()

    def __init__(self, root: Optional[str] = None) -> None:
        self.root = Path(root).expanduser() if root else None

    def require_root(self) -> Path:
        if self.root is None or not self.root.exists():
            raise DatasetUnavailableError(
                f"{self.dataset_name} is not available. Set dataset.root to a valid local dataset directory; "
                "no samples or action labels have been fabricated."
            )
        return self.root

    @abstractmethod
    def __getitem__(self, index: int) -> Dict[str, Any]: ...

    @abstractmethod
    def __len__(self) -> int: ...
