"""nuScenes image-sequence loader using a prepared JSONL manifest."""
from .manifest_dataset import ManifestDrivingDataset
from .base_dataset import ActionMapping

class NuScenesDataset(ManifestDrivingDataset):
    dataset_name = "nuScenes"
    action_mapping = ActionMapping(notes="nuScenes does not provide these control labels as a canonical target. Supply action labels only when produced by a documented preprocessing pipeline.")
